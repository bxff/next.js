import { nextTestSetup } from 'e2e-utils'

describe('FOUC handling', () => {
  const { next } = nextTestSetup({
    files: __dirname,
  })

  it('should remove FOUC prevention styles after hydration', async () => {
    const browser = await next.browser('/')

    // Wait for page content to render
    await browser.waitForElementByCss('#content')

    // After hydration, data-next-hide-fouc styles should be removed
    const foucElements = await browser.eval(
      `document.querySelectorAll('[data-next-hide-fouc]').length`
    )
    expect(foucElements).toBe(0)
  })

  it('should not have body hidden after hydration', async () => {
    const browser = await next.browser('/')

    await browser.waitForElementByCss('#content')

    // body should be visible (display should not be 'none')
    const bodyDisplay = await browser.eval(
      `window.getComputedStyle(document.body).display`
    )
    expect(bodyDisplay).not.toBe('none')
  })
})
