import { createElement } from 'react'
import katex from 'katex'

// KaTeX writes the formula as MathML (no extra stylesheet or fonts). The markup is turned into React
// elements instead of being injected as raw HTML.
const toReact = (node, key) => {
  if (node.nodeType === 3) return node.textContent
  if (node.nodeType !== 1) return null
  const props = { key }
  for (const { name, value } of node.attributes) {
    if (name === 'xmlns') continue
    if (name === 'class') props.className = value
    else if (name === 'style') {
      props.style = Object.fromEntries(
        value
          .split(';')
          .filter(Boolean)
          .map((rule) => {
            const [prop, val] = rule.split(':')
            return [prop.trim().replace(/-(\w)/g, (_, c) => c.toUpperCase()), val.trim()]
          }),
      )
    } else props[name] = value
  }
  return createElement(node.localName, props, ...[...node.childNodes].map((child, i) => toReact(child, i)))
}

export const Formula = ({ tex }) => {
  const html = katex.renderToString(tex, { output: 'mathml', displayMode: true })
  const body = new DOMParser().parseFromString(html, 'text/html').body
  return <div className="formula">{[...body.childNodes].map((node, i) => toReact(node, i))}</div>
}
