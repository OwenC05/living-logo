// Runs a trained NCA on the GPU with WebGL2 and draws it into a canvas.

import { fireThreshold } from './hash'
import {
  DISPLAY_SHADER,
  VERTEX_SHADER,
  maskShader,
  updateShader,
} from './shaders'
import {
  packWeights,
  type Cell,
  type GridSize,
  type NcaWeights,
} from './weights'

export type Look = 'cells' | 'smooth'
export type Rgb = [number, number, number]

export type RuntimeOptions = {
  /** Simulation speed. Default 60. */
  stepsPerSecond?: number
  /** 'cells' draws crisp squares; 'smooth' interpolates between cells. */
  look?: Look
  /** Drag to erase, double-click to regrow. Default true. */
  interactive?: boolean
  /** Eraser radius in cells. Default 7% of the grid. */
  brushRadius?: number
  /** Paint with this colour (0-1 RGB) instead of the trained colours. */
  tint?: Rgb | null
  /** Seed of the update-mask hash. Default random. */
  hashSeed?: number
  /** Override the grid size and seed cell stored with the weights. */
  grid?: GridSize
  seed?: Cell
  /** Cap on devicePixelRatio for the canvas resolution. Default 2. */
  maxPixelRatio?: number
  /**
   * 'auto' (default) uses float32 textures where the GPU can render to them
   * and float16 otherwise; 'float16' always uses float16.
   */
  precision?: 'auto' | 'float16'
  /** Called if the browser drops the WebGL context. */
  onContextLost?: () => void
}

export class UnsupportedError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'UnsupportedError'
  }
}

type Program = {
  program: WebGLProgram
  uniforms: Map<string, WebGLUniformLocation>
}

type Target = { framebuffer: WebGLFramebuffer; textures: WebGLTexture[] }

type Format = { internal: number; label: 'float32' | 'float16' }

const MAX_STEPS_PER_FRAME = 8

export class LivingLogoRuntime {
  readonly canvas: HTMLCanvasElement
  readonly gl: WebGL2RenderingContext
  readonly grid: GridSize
  readonly seedCell: Cell
  readonly precision: 'float32' | 'float16'

  private readonly weights: NcaWeights
  private readonly textureCount: number
  private readonly threshold: number
  private readonly vao: WebGLVertexArrayObject
  private readonly weightTexture: WebGLTexture
  private readonly update: Program
  private readonly mask: Program
  private readonly display: Program
  // Three buffers rotate: the mask pass reads the state before the step and
  // the unmasked update, and writes the third.
  private readonly targets: Target[]
  private current = 0
  private stepCount = 0
  private hashSeed: number

  private stepsPerSecond: number
  private look: Look
  private tint: Rgb | null
  private brushRadius: number
  private interactive = false
  private maxPixelRatio: number
  private onContextLost?: () => void

  private frame = 0
  private lastTime = 0
  private pending = 0
  private disposed = false
  private lost = false
  private resizeObserver: ResizeObserver | null = null
  private pointerId: number | null = null
  private brushFrom: Cell | null = null
  private brushTo: Cell | null = null

  constructor(
    canvas: HTMLCanvasElement,
    weights: NcaWeights,
    options: RuntimeOptions = {}
  ) {
    this.canvas = canvas
    this.weights = weights
    this.grid = options.grid ?? weights.grid
    this.seedCell = options.seed ?? weights.seed
    this.textureCount = weights.channels / 4
    this.threshold = fireThreshold(weights.fireRate)
    this.hashSeed = (options.hashSeed ?? Math.random() * 2 ** 32) >>> 0
    this.stepsPerSecond = options.stepsPerSecond ?? 60
    this.look = options.look ?? 'cells'
    this.tint = options.tint ?? null
    this.brushRadius =
      options.brushRadius ??
      Math.max(2, 0.07 * Math.min(this.grid.width, this.grid.height))
    this.maxPixelRatio = options.maxPixelRatio ?? 2
    this.onContextLost = options.onContextLost

    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: 'low-power',
    })
    if (!gl) throw new UnsupportedError('WebGL2 is not available')
    this.gl = gl

    try {
      this.update = this.compile(updateShader(weights.channels, weights.hidden))
      this.mask = this.compile(maskShader(weights.channels))
      this.display = this.compile(DISPLAY_SHADER)

      const packed = packWeights(weights)
      this.weightTexture = this.createTexture(
        gl.RGBA32F,
        packed.width,
        packed.height,
        packed.data
      )

      let targets: Target[] | null = null
      let format: Format | null = null
      const formats = this.renderableFormats().filter(
        (f) => options.precision !== 'float16' || f.label === 'float16'
      )
      for (const candidate of formats) {
        targets = this.createTargets(candidate)
        if (targets) {
          format = candidate
          break
        }
      }
      if (!targets || !format) {
        throw new UnsupportedError('cannot render to float textures')
      }
      this.targets = targets
      this.precision = format.label

      const vao = gl.createVertexArray()
      if (!vao) throw new Error('could not create a vertex array')
      this.vao = vao
    } catch (error) {
      this.loseContext()
      throw error
    }

    canvas.addEventListener('webglcontextlost', this.handleContextLost)
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize())
      this.resizeObserver.observe(canvas)
    }
    this.setInteractive(options.interactive ?? true)
    this.reset()
    this.resize()
  }

  /** Start the animation loop. */
  start(): void {
    if (this.frame || this.disposed || this.lost) return
    this.lastTime = performance.now()
    this.frame = requestAnimationFrame(this.tick)
  }

  /** Pause the animation loop; the state is kept. */
  stop(): void {
    if (this.frame) cancelAnimationFrame(this.frame)
    this.frame = 0
  }

  get running(): boolean {
    return this.frame !== 0
  }

  get steps(): number {
    return this.stepCount
  }

  /** Back to a single live cell. */
  reset(): void {
    const gl = this.gl
    const { width, height } = this.grid
    const { x, y } = this.seedCell
    const at = (y * width + x) * 4
    this.targets[this.current].textures.forEach((texture, t) => {
      const data = new Float32Array(width * height * 4)
      // Alpha and every hidden channel start at 1; colour starts at 0.
      if (t === 0) data[at + 3] = 1
      else data.fill(1, at, at + 4)
      gl.bindTexture(gl.TEXTURE_2D, texture)
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        gl.RGBA,
        gl.FLOAT,
        data
      )
    })
    this.stepCount = 0
  }

  /** Advance the automaton by `count` steps without drawing. */
  step(count = 1): void {
    if (this.lost) return
    const gl = this.gl
    const { width, height } = this.grid
    gl.viewport(0, 0, width, height)
    gl.bindVertexArray(this.vao)
    for (let n = 0; n < count; n++) {
      const before = this.targets[this.current]
      const after = this.targets[(this.current + 1) % 3]
      const next = this.targets[(this.current + 2) % 3]

      gl.useProgram(this.update.program)
      before.textures.forEach((texture, t) =>
        this.bindSampler(this.update, `uState${t}`, t, texture)
      )
      this.bindSampler(
        this.update,
        'uWeights',
        this.textureCount,
        this.weightTexture
      )
      gl.uniform2i(this.uniform(this.update, 'uSize'), width, height)
      gl.uniform1ui(this.uniform(this.update, 'uStep'), this.stepCount >>> 0)
      gl.uniform1ui(this.uniform(this.update, 'uHashSeed'), this.hashSeed)
      gl.uniform1ui(this.uniform(this.update, 'uThreshold'), this.threshold)
      gl.uniform1f(
        this.uniform(this.update, 'uAliveThreshold'),
        this.weights.aliveThreshold
      )
      gl.bindFramebuffer(gl.FRAMEBUFFER, after.framebuffer)
      gl.drawArrays(gl.TRIANGLES, 0, 3)

      gl.useProgram(this.mask.program)
      this.bindSampler(this.mask, 'uBefore', 0, before.textures[0])
      after.textures.forEach((texture, t) =>
        this.bindSampler(this.mask, `uAfter${t}`, t + 1, texture)
      )
      gl.uniform2i(this.uniform(this.mask, 'uSize'), width, height)
      gl.uniform1f(
        this.uniform(this.mask, 'uAliveThreshold'),
        this.weights.aliveThreshold
      )
      const erase = this.brushFrom && this.brushTo
      gl.uniform1i(this.uniform(this.mask, 'uErase'), erase ? 1 : 0)
      if (this.brushFrom && this.brushTo) {
        gl.uniform2f(
          this.uniform(this.mask, 'uEraseFrom'),
          this.brushFrom.x,
          this.brushFrom.y
        )
        gl.uniform2f(
          this.uniform(this.mask, 'uEraseTo'),
          this.brushTo.x,
          this.brushTo.y
        )
        gl.uniform1f(this.uniform(this.mask, 'uEraseRadius'), this.brushRadius)
        // The stroke has been applied; keep only its end for the next move.
        this.brushFrom = this.pointerId === null ? null : this.brushTo
        if (this.pointerId === null) this.brushTo = null
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, next.framebuffer)
      gl.drawArrays(gl.TRIANGLES, 0, 3)

      this.current = (this.current + 2) % 3
      this.stepCount++
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
  }

  /** Draw the current state into the canvas. */
  render(): void {
    if (this.lost) return
    const gl = this.gl
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    gl.viewport(0, 0, this.canvas.width, this.canvas.height)
    gl.bindVertexArray(this.vao)
    gl.useProgram(this.display.program)
    this.bindSampler(
      this.display,
      'uState0',
      0,
      this.targets[this.current].textures[0]
    )
    gl.uniform2i(
      this.uniform(this.display, 'uSize'),
      this.grid.width,
      this.grid.height
    )
    gl.uniform2f(
      this.uniform(this.display, 'uCanvas'),
      this.canvas.width,
      this.canvas.height
    )
    gl.uniform1i(
      this.uniform(this.display, 'uSmooth'),
      this.look === 'smooth' ? 1 : 0
    )
    const tint = this.tint
    gl.uniform4f(
      this.uniform(this.display, 'uTint'),
      tint?.[0] ?? 0,
      tint?.[1] ?? 0,
      tint?.[2] ?? 0,
      tint ? 1 : 0
    )
    gl.drawArrays(gl.TRIANGLES, 0, 3)
  }

  /**
   * The current state, channel-major: index (channel * height + y) * width + x.
   */
  readState(): Float32Array {
    const gl = this.gl
    const { width, height } = this.grid
    const plane = width * height
    const out = new Float32Array(this.weights.channels * plane)
    const pixels = new Float32Array(plane * 4)
    gl.bindFramebuffer(
      gl.READ_FRAMEBUFFER,
      this.targets[this.current].framebuffer
    )
    for (let t = 0; t < this.textureCount; t++) {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + t)
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, pixels)
      for (let i = 0; i < plane; i++) {
        for (let q = 0; q < 4; q++) {
          out[(4 * t + q) * plane + i] = pixels[i * 4 + q]
        }
      }
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null)
    return out
  }

  /** Erase along a stroke, in cell units (y counts rows from the top). */
  erase(from: Cell, to: Cell = from): void {
    this.brushFrom = from
    this.brushTo = to
  }

  setSpeed(stepsPerSecond: number): void {
    this.stepsPerSecond = Math.max(0, stepsPerSecond)
  }

  setLook(look: Look): void {
    this.look = look
    if (!this.frame) this.render()
  }

  setTint(tint: Rgb | null): void {
    this.tint = tint
    if (!this.frame) this.render()
  }

  setInteractive(interactive: boolean): void {
    if (interactive === this.interactive) return
    this.interactive = interactive
    const c = this.canvas
    if (interactive) {
      c.addEventListener('pointerdown', this.handlePointerDown)
      c.addEventListener('pointermove', this.handlePointerMove)
      c.addEventListener('pointerup', this.handlePointerUp)
      c.addEventListener('pointercancel', this.handlePointerUp)
      c.addEventListener('dblclick', this.handleDoubleClick)
    } else {
      c.removeEventListener('pointerdown', this.handlePointerDown)
      c.removeEventListener('pointermove', this.handlePointerMove)
      c.removeEventListener('pointerup', this.handlePointerUp)
      c.removeEventListener('pointercancel', this.handlePointerUp)
      c.removeEventListener('dblclick', this.handleDoubleClick)
      this.pointerId = null
    }
    // While interactive, a drag on the logo scratches it instead of scrolling.
    c.style.touchAction = interactive ? 'none' : ''
    c.style.cursor = interactive ? 'crosshair' : ''
  }

  /** Stop, release every GPU resource and drop the context. */
  dispose(): void {
    if (this.disposed) return
    this.disposed = true
    this.stop()
    this.setInteractive(false)
    this.resizeObserver?.disconnect()
    this.canvas.removeEventListener('webglcontextlost', this.handleContextLost)
    if (!this.lost) {
      const gl = this.gl
      for (const target of this.targets) {
        gl.deleteFramebuffer(target.framebuffer)
        target.textures.forEach((texture) => gl.deleteTexture(texture))
      }
      gl.deleteTexture(this.weightTexture)
      gl.deleteVertexArray(this.vao)
      for (const p of [this.update, this.mask, this.display]) {
        gl.deleteProgram(p.program)
      }
    }
    this.loseContext()
  }

  private tick = (now: number): void => {
    this.frame = requestAnimationFrame(this.tick)
    const elapsed = Math.min(now - this.lastTime, 100)
    this.lastTime = now
    this.pending += (elapsed / 1000) * this.stepsPerSecond
    const steps = Math.min(Math.floor(this.pending), MAX_STEPS_PER_FRAME)
    this.pending -= Math.floor(this.pending)
    if (steps > 0) this.step(steps)
    this.render()
  }

  private resize(): void {
    const ratio = Math.min(window.devicePixelRatio || 1, this.maxPixelRatio)
    const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio))
    const height = Math.max(1, Math.round(this.canvas.clientHeight * ratio))
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width
      this.canvas.height = height
      if (!this.frame) this.render()
    }
  }

  private toCell(event: PointerEvent): Cell {
    const box = this.canvas.getBoundingClientRect()
    return {
      x: ((event.clientX - box.left) / box.width) * this.grid.width,
      y: ((event.clientY - box.top) / box.height) * this.grid.height,
    }
  }

  private handlePointerDown = (event: PointerEvent): void => {
    if (event.pointerType === 'mouse' && event.button !== 0) return
    this.pointerId = event.pointerId
    this.canvas.setPointerCapture(event.pointerId)
    const cell = this.toCell(event)
    this.erase(cell, cell)
    event.preventDefault()
  }

  private handlePointerMove = (event: PointerEvent): void => {
    if (event.pointerId !== this.pointerId) return
    const cell = this.toCell(event)
    this.brushFrom = this.brushFrom ?? cell
    this.brushTo = cell
  }

  private handlePointerUp = (event: PointerEvent): void => {
    if (event.pointerId !== this.pointerId) return
    this.pointerId = null
    if (this.canvas.hasPointerCapture(event.pointerId)) {
      this.canvas.releasePointerCapture(event.pointerId)
    }
  }

  private handleDoubleClick = (): void => {
    this.reset()
  }

  private handleContextLost = (event: Event): void => {
    event.preventDefault()
    this.lost = true
    this.stop()
    this.onContextLost?.()
  }

  private loseContext(): void {
    this.gl?.getExtension('WEBGL_lose_context')?.loseContext()
  }

  private renderableFormats(): Format[] {
    const gl = this.gl
    if (gl.getExtension('EXT_color_buffer_float')) {
      return [
        { internal: gl.RGBA32F, label: 'float32' },
        { internal: gl.RGBA16F, label: 'float16' },
      ]
    }
    if (gl.getExtension('EXT_color_buffer_half_float')) {
      return [{ internal: gl.RGBA16F, label: 'float16' }]
    }
    return []
  }

  private createTargets(format: Format): Target[] | null {
    const gl = this.gl
    const { width, height } = this.grid
    const targets: Target[] = []
    for (let i = 0; i < 3; i++) {
      const framebuffer = gl.createFramebuffer()
      if (!framebuffer) return null
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer)
      const textures: WebGLTexture[] = []
      for (let t = 0; t < this.textureCount; t++) {
        const texture = this.createTexture(format.internal, width, height, null)
        gl.framebufferTexture2D(
          gl.FRAMEBUFFER,
          gl.COLOR_ATTACHMENT0 + t,
          gl.TEXTURE_2D,
          texture,
          0
        )
        textures.push(texture)
      }
      gl.drawBuffers(textures.map((_, t) => gl.COLOR_ATTACHMENT0 + t))
      targets.push({ framebuffer, textures })
      const complete =
        gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE
      if (!complete) {
        for (const target of targets) {
          gl.deleteFramebuffer(target.framebuffer)
          target.textures.forEach((texture) => gl.deleteTexture(texture))
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null)
        return null
      }
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null)
    return targets
  }

  private createTexture(
    internal: number,
    width: number,
    height: number,
    data: Float32Array | null
  ): WebGLTexture {
    const gl = this.gl
    const texture = gl.createTexture()
    if (!texture) throw new Error('could not create a texture')
    gl.bindTexture(gl.TEXTURE_2D, texture)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texStorage2D(gl.TEXTURE_2D, 1, internal, width, height)
    if (data) {
      gl.texSubImage2D(
        gl.TEXTURE_2D,
        0,
        0,
        0,
        width,
        height,
        gl.RGBA,
        gl.FLOAT,
        data
      )
    }
    return texture
  }

  private compile(fragmentSource: string): Program {
    const gl = this.gl
    const shader = (type: number, source: string): WebGLShader => {
      const s = gl.createShader(type)
      if (!s) throw new Error('could not create a shader')
      gl.shaderSource(s, source)
      gl.compileShader(s)
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s)
        gl.deleteShader(s)
        throw new Error(`shader did not compile: ${log}`)
      }
      return s
    }
    const vertex = shader(gl.VERTEX_SHADER, VERTEX_SHADER)
    const fragment = shader(gl.FRAGMENT_SHADER, fragmentSource)
    const program = gl.createProgram()
    if (!program) throw new Error('could not create a program')
    gl.attachShader(program, vertex)
    gl.attachShader(program, fragment)
    gl.linkProgram(program)
    gl.deleteShader(vertex)
    gl.deleteShader(fragment)
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`program did not link: ${gl.getProgramInfoLog(program)}`)
    }
    const uniforms = new Map<string, WebGLUniformLocation>()
    const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) as number
    for (let i = 0; i < count; i++) {
      const info = gl.getActiveUniform(program, i)
      const location = info && gl.getUniformLocation(program, info.name)
      if (info && location) uniforms.set(info.name, location)
    }
    return { program, uniforms }
  }

  private uniform(p: Program, name: string): WebGLUniformLocation | null {
    // Inactive uniforms (optimised away) are simply skipped by WebGL.
    return p.uniforms.get(name) ?? null
  }

  private bindSampler(
    p: Program,
    name: string,
    unit: number,
    texture: WebGLTexture
  ): void {
    const gl = this.gl
    gl.activeTexture(gl.TEXTURE0 + unit)
    gl.bindTexture(gl.TEXTURE_2D, texture)
    gl.uniform1i(this.uniform(p, name), unit)
  }
}
