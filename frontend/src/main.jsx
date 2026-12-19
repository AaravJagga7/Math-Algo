import { createRoot } from 'react-dom/client'
import '@fontsource-variable/archivo/wdth.css'

const root = createRoot(document.getElementById('root'))
if (location.search === '?lesson') {
  Promise.all([import('./App.jsx'), import('./styles.css'), import('katex/dist/katex.min.css')])
    .then(([{default: Lesson}]) => root.render(<Lesson />))
} else {
  import('./Studio.jsx').then(({default: Studio}) => root.render(<Studio />))
}
