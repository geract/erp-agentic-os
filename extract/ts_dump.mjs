// The TypeScript twin of prism_dump.rb: one JSON record per line for the graph.
//   file       {kind:"file", file}
//   ts_symbol  {kind:"ts_symbol", name:"<file>#<Name>", file, line, exported}   top-level function, class, const
//   import     {kind:"import", from:<file>, to:<file>}                           "@/x" and relative imports resolved to a file
//   call       {kind:"call", from:"<file>#<Name>", name, receiver}             identifier calls, member calls and JSX tags
// usage: node ts_dump.mjs <frontend root> <file or dir relative to it> <prefix for emitted paths>
import { createRequire } from "node:module";
import { readdirSync, statSync, existsSync, readFileSync } from "node:fs";
import { join, dirname, relative, resolve } from "node:path";

const [root, target, prefix] = process.argv.slice(2);
if (!root || !target || prefix === undefined) {
  console.error("usage: ts_dump.mjs <frontend root> <file or dir> <prefix>");
  process.exit(2);
}
const ts = createRequire(join(root, "package.json"))("typescript");
const EXTS = [".ts", ".tsx", ".js", ".jsx"];

function files(path) {
  const stat = statSync(path);
  if (stat.isFile()) return /\.(ts|tsx)$/.test(path) && !path.endsWith(".d.ts") ? [path] : [];
  return readdirSync(path).sort().flatMap((name) => name === "node_modules" ? [] : files(join(path, name)));
}

function resolveImport(from, spec) {
  let base;
  if (spec.startsWith("@/")) base = join(root, "src", spec.slice(2));
  else if (spec.startsWith(".")) base = resolve(dirname(from), spec);
  else return null;
  for (const candidate of [base, ...EXTS.map((e) => base + e), ...EXTS.map((e) => join(base, "index" + e))]) {
    if (existsSync(candidate) && statSync(candidate).isFile()) return candidate;
  }
  return null;
}

const emit = (record) => console.log(JSON.stringify(record));
const rel = (abs) => prefix + relative(root, abs);

function exported(node) {
  return (ts.getCombinedModifierFlags(node) & ts.ModifierFlags.Export) !== 0;
}

function calls(node, from, source) {
  const visit = (n) => {
    if (ts.isCallExpression(n) || ts.isNewExpression(n)) {
      const callee = n.expression;
      if (ts.isIdentifier(callee)) {
        emit({ kind: "call", from, name: callee.text, receiver: null, file: rel(source.fileName), line: line(source, n) });
      } else if (ts.isPropertyAccessExpression(callee)) {
        const receiver = ts.isIdentifier(callee.expression) ? callee.expression.text : null;
        emit({ kind: "call", from, name: callee.name.text, receiver, file: rel(source.fileName), line: line(source, n) });
      }
    } else if (ts.isJsxOpeningElement(n) || ts.isJsxSelfClosingElement(n)) {
      const tag = n.tagName;
      if (ts.isIdentifier(tag) && /^[A-Z]/.test(tag.text)) {
        emit({ kind: "call", from, name: tag.text, receiver: null, file: rel(source.fileName), line: line(source, n) });
      }
    }
    ts.forEachChild(n, visit);
  };
  ts.forEachChild(node, visit);
}

const line = (source, node) => source.getLineAndCharacterOfPosition(node.getStart(source)).line + 1;
const endLine = (source, node) => source.getLineAndCharacterOfPosition(node.getEnd()).line + 1;

for (const path of files(resolve(root, target))) {
  const file = rel(path);
  const source = ts.createSourceFile(path, readFileSync(path, "utf8"), ts.ScriptTarget.Latest, true,
                                     path.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  emit({ kind: "file", file });
  for (const statement of source.statements) {
    if (ts.isImportDeclaration(statement) && ts.isStringLiteral(statement.moduleSpecifier)) {
      const to = resolveImport(path, statement.moduleSpecifier.text);
      if (to) emit({ kind: "import", from: file, to: rel(to), file });
    } else if (ts.isFunctionDeclaration(statement) && statement.name) {
      const name = `${file}#${statement.name.text}`;
      emit({ kind: "ts_symbol", name, file, line: line(source, statement), end_line: endLine(source, statement),
             exported: exported(statement) });
      calls(statement, name, source);
    } else if (ts.isClassDeclaration(statement) && statement.name) {
      const name = `${file}#${statement.name.text}`;
      emit({ kind: "ts_symbol", name, file, line: line(source, statement), end_line: endLine(source, statement),
             exported: exported(statement) });
      calls(statement, name, source);
    } else if (ts.isVariableStatement(statement)) {
      for (const declaration of statement.declarationList.declarations) {
        if (!ts.isIdentifier(declaration.name)) continue;
        const name = `${file}#${declaration.name.text}`;
        emit({ kind: "ts_symbol", name, file, line: line(source, declaration), end_line: endLine(source, declaration),
               exported: exported(statement) });
        calls(declaration, name, source);
      }
    } else if (ts.isExportAssignment(statement)) {
      // `export default X` re-exports a symbol declared above; nothing new to record.
    }
  }
}
