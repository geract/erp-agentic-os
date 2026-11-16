// What a TypeScript source becomes without its types and comments: proof.py compares two of these to tell a
// change that can run from one that only the compiler reads. argv: the typescript package, the file's name.
const ts = require(process.argv[2]);
const source = require("fs").readFileSync(0, "utf8");
const done = ts.transpileModule(source, {
  fileName: process.argv[3],
  compilerOptions: { target: ts.ScriptTarget.ESNext, jsx: ts.JsxEmit.Preserve, removeComments: true },
});
process.stdout.write(done.outputText);
