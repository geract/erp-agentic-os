// Parse gate for .ts/.tsx writes, the twin of files.py's Prism check: the file's own TypeScript
// (frontend/node_modules) parses stdin and prints "line: message" per syntax error, exit 1.
const ts = require(process.argv[2]);
const source = require("fs").readFileSync(0, "utf8");
const kind = process.argv[3].endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
const file = ts.createSourceFile(process.argv[3], source, ts.ScriptTarget.Latest, true, kind);
const errors = file.parseDiagnostics || [];
for (const d of errors) {
  const { line } = file.getLineAndCharacterOfPosition(d.start || 0);
  console.log(`${line + 1}: ${ts.flattenDiagnosticMessageText(d.messageText, "\n")}`);
}
process.exit(errors.length ? 1 : 0);
