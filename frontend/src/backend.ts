/**
 * Is the Python backend there?
 *
 * The same build runs three ways: with the backend (live training), with `?demo`, and on a static host such as Vercel that has
 * no backend at all. This is the short probe that tells them apart, so the page can fall back to the recorded demo by itself.
 */
export async function detectBackend(attempts = 3): Promise<boolean> {
  for (let i = 0; i < attempts; i++) {
    const ctl = new AbortController()
    const timer = window.setTimeout(() => ctl.abort(), 2500)
    try {
      const res = await fetch('/api/health', { signal: ctl.signal, cache: 'no-store' })
      // A static host answers 404 (or its index.html with 200): a definite "no backend", so don't wait around.
      if (res.status >= 500) throw new Error('backend not ready') // dev proxy / gateway with nothing behind it yet: retry below
      if (!res.ok) return false
      const info = await res.json().catch(() => null)
      return !!info && info.ok === true
    } catch {
      if (i < attempts - 1) await new Promise((r) => window.setTimeout(r, 700)) // unreachable or still starting up
    } finally {
      window.clearTimeout(timer)
    }
  }
  return false
}
