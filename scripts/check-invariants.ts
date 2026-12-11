import { resolve } from "node:path";
import * as ts from "typescript/unstable/ast";
import { API } from "typescript/unstable/sync";

const transportModules = new Set([
  "chalk", "readline", "readline/promises", "http", "https", "http2",
  "net", "tls", "express", "fastify", "hono", "ws", "undici", "sqlite",
]);

function isTransportModule(specifier: string): boolean {
  const name = specifier.replace(/^node:/, "");
  return transportModules.has(name) ||
    /(?:^|\/)(?:ui|cli|transport|server|daemon)(?:[/.]|$)/.test(name);
}

function importedModule(node: ts.Node): ts.Expression | undefined {
  if (ts.isImportDeclaration(node) || ts.isExportDeclaration(node)) {
    return node.moduleSpecifier;
  }
  if (ts.isExternalModuleReference(node)) return node.expression;
  if (ts.isImportTypeNode(node) && ts.isLiteralTypeNode(node.argument)) {
    return node.argument.literal;
  }
  if (ts.isCallExpression(node) && (
    node.expression.kind === ts.SyntaxKind.ImportKeyword ||
    (ts.isIdentifier(node.expression) && node.expression.text === "require")
  )) {
    return node.arguments[0];
  }
}

function literalText(node: ts.Node | undefined): string | undefined {
  if (node?.kind === ts.SyntaxKind.StringLiteral ||
    node?.kind === ts.SyntaxKind.NoSubstitutionTemplateLiteral) {
    return (node as ts.StringLiteralLike).text;
  }
}

function isProcessCwd(node: ts.Node): boolean {
  if (ts.isPropertyAccessExpression(node) || ts.isElementAccessExpression(node)) {
    const member = ts.isPropertyAccessExpression(node) ? node.name : node.argumentExpression;
    return ts.isIdentifier(node.expression) && node.expression.text === "process" &&
      (ts.isIdentifier(member) ? member.text : literalText(member)) === "cwd";
  }
  return false;
}

function checkSource(file: string, source: ts.SourceFile): void {
  const visit = (node: ts.Node): void => {
    const moduleName = literalText(importedModule(node));
    let violation: string | undefined;
    if (file === "src/tools.ts") {
      if (isProcessCwd(node) || moduleName === "node:process" || moduleName === "process") {
        violation = "Resolve workspace paths through ctx.cwd.";
      }
    } else if (moduleName && isTransportModule(moduleName)) {
      violation = `Keep the agent core headless. Move the ${moduleName} import to an adapter.`;
    }
    if (violation) {
      const { line, character } = source.getLineAndCharacterOfPosition(node.getStart(source));
      console.error(`${file}:${line + 1}:${character + 1} ${violation}`);
      process.exitCode = 1;
    }
    node.forEachChild(visit);
  };
  visit(source);
}

const files = ["src/loop.ts", "src/session.ts", "src/tools.ts"];
const api = new API();
try {
  using snapshot = api.updateSnapshot({ openFiles: files.map((file) => resolve(file)) });
  for (const file of files) {
    const absolute = resolve(file);
    const source = snapshot.getDefaultProjectForFile(absolute)?.program.getSourceFile(absolute);
    if (!source) throw new Error(`Cannot check missing source file ${file}`);
    checkSource(file, source);
  }
} finally {
  api.close();
}
