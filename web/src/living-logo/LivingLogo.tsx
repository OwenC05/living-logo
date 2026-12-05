'use client'

import { useEffect, useRef, useState, type CSSProperties } from 'react'

import { LivingLogoRuntime, type Look, type Rgb } from './runtime'
import { loadWeights } from './weights'

export type LivingLogoProps = {
  /** Weights exported by `python -m nca.export`, e.g. '/nca/oc.json'. */
  src: string
  /**
   * Still picture of the grown logo (written next to the weights by the
   * export). Shown when WebGL2 is missing and when the visitor prefers
   * reduced motion.
   */
  fallbackSrc: string
  /** Accessible name, e.g. 'Owen Cheung logo'. */
  label: string
  /** Width and height: pixels or any CSS length. Default 240. */
  size?: number | string
  /**
   * Draw in this CSS colour instead of the trained colours. 'currentColor'
   * follows the text colour, so classes such as
   * 'text-blue-600 dark:text-blue-400' theme the logo.
   */
  color?: string
  /** 'cells' draws crisp squares (default); 'smooth' blends between cells. */
  look?: Look
  /** Simulation speed. Default 60. */
  stepsPerSecond?: number
  /** Drag to scratch the logo, double-click to regrow it. Default true. */
  interactive?: boolean
  className?: string
  style?: CSSProperties
  title?: string
}

type Mode = 'loading' | 'live' | 'still'

/**
 * A logo that grows from a single cell and heals when scratched: a neural
 * cellular automaton running on the GPU.
 */
export function LivingLogo({
  src,
  fallbackSrc,
  label,
  size = 240,
  color,
  look = 'cells',
  stepsPerSecond = 60,
  interactive = true,
  className,
  style,
  title,
}: LivingLogoProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const runtimeRef = useRef<LivingLogoRuntime | null>(null)
  const [mode, setMode] = useState<Mode>('loading')

  useEffect(() => {
    const host = hostRef.current
    if (!host) return
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setMode('still')
      return
    }
    const controller = new AbortController()
    let runtime: LivingLogoRuntime | null = null
    let observer: IntersectionObserver | null = null

    loadWeights(src, controller.signal)
      .then((weights) => {
        if (controller.signal.aborted) return
        // A fresh canvas per mount: a context, once lost, cannot be reused.
        const canvas = document.createElement('canvas')
        canvas.style.display = 'block'
        canvas.style.width = '100%'
        canvas.style.height = '100%'
        host.appendChild(canvas)
        try {
          runtime = new LivingLogoRuntime(canvas, weights, {
            interactive: false,
            onContextLost: () => setMode('still'),
          })
        } catch (error) {
          canvas.remove()
          throw error
        }
        runtimeRef.current = runtime
        // Grow only while on screen, so visitors see it happen.
        observer = new IntersectionObserver((entries) => {
          if (entries.some((entry) => entry.isIntersecting)) runtime?.start()
          else runtime?.stop()
        })
        observer.observe(host)
        setMode('live')
      })
      .catch((error: unknown) => {
        if (controller.signal.aborted) return
        console.warn('LivingLogo: showing the still image instead.', error)
        setMode('still')
      })

    return () => {
      controller.abort()
      observer?.disconnect()
      runtime?.dispose()
      runtime?.canvas.remove()
      runtimeRef.current = null
    }
  }, [src])

  useEffect(() => {
    runtimeRef.current?.setLook(look)
  }, [look, mode])

  useEffect(() => {
    runtimeRef.current?.setSpeed(stepsPerSecond)
  }, [stepsPerSecond, mode])

  useEffect(() => {
    runtimeRef.current?.setInteractive(interactive)
  }, [interactive, mode])

  useEffect(() => {
    const host = hostRef.current
    const runtime = runtimeRef.current
    if (!host || !runtime) return
    if (!color) {
      runtime.setTint(null)
      return
    }
    let timer = 0
    const apply = () => runtime.setTint(resolveColor(host, color))
    // Theme switches often animate colours; read again once that settles.
    const onThemeChange = () => {
      apply()
      window.clearTimeout(timer)
      timer = window.setTimeout(apply, 400)
    }
    apply()
    const observer = new MutationObserver(onThemeChange)
    for (const element of [document.documentElement, document.body]) {
      observer.observe(element, {
        attributes: true,
        attributeFilter: ['class', 'style', 'data-theme'],
      })
    }
    const scheme = window.matchMedia('(prefers-color-scheme: dark)')
    scheme.addEventListener('change', onThemeChange)
    return () => {
      observer.disconnect()
      scheme.removeEventListener('change', onThemeChange)
      window.clearTimeout(timer)
    }
  }, [color, mode])

  const still: CSSProperties =
    mode !== 'still'
      ? {}
      : color
        ? {
            backgroundColor: color,
            WebkitMaskImage: `url("${fallbackSrc}")`,
            maskImage: `url("${fallbackSrc}")`,
            WebkitMaskSize: 'contain',
            maskSize: 'contain',
            WebkitMaskRepeat: 'no-repeat',
            maskRepeat: 'no-repeat',
            WebkitMaskPosition: 'center',
            maskPosition: 'center',
          }
        : {
            backgroundImage: `url("${fallbackSrc}")`,
            backgroundSize: 'contain',
            backgroundRepeat: 'no-repeat',
            backgroundPosition: 'center',
          }

  return (
    <div
      ref={hostRef}
      role="img"
      aria-label={label}
      title={title}
      className={className}
      data-living-logo={mode}
      style={{
        position: 'relative',
        width: size,
        height: size,
        ...still,
        ...style,
      }}
    />
  )
}

let swatch: CanvasRenderingContext2D | null = null

/** Any CSS colour (including currentColor and var()) as 0-1 sRGB. */
function resolveColor(host: HTMLElement, color: string): Rgb | null {
  const probe = document.createElement('span')
  probe.style.display = 'none'
  probe.style.color = color
  host.appendChild(probe)
  const computed = getComputedStyle(probe).color
  probe.remove()
  if (!swatch) {
    const canvas = document.createElement('canvas')
    canvas.width = canvas.height = 1
    swatch = canvas.getContext('2d', { willReadFrequently: true })
  }
  if (!swatch) return null
  swatch.clearRect(0, 0, 1, 1)
  swatch.fillStyle = '#000'
  swatch.fillStyle = computed
  swatch.fillRect(0, 0, 1, 1)
  const pixel = swatch.getImageData(0, 0, 1, 1).data
  return [pixel[0] / 255, pixel[1] / 255, pixel[2] / 255]
}
