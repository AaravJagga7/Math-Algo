# Interactive lesson

React front end for `../REPORT.md`. It reads `../data/pima-indians-diabetes.csv` and trains the models in the browser.

```
npm install
npm run dev      # http://localhost:5180
npm test         # compares the JavaScript solvers with the Python results
npm run build    # static site in dist/
```

## Live site

https://newton-diabetes-lesson.vercel.app

To publish changes (the build empties `dist`, so link it again each time):

```
npm run build
cd dist
npx vercel link --yes --project newton-diabetes-lesson
npx vercel deploy --prod
```
