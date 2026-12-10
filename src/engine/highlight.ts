export type TokenType =
  | 'keyword'
  | 'builtin'
  | 'number'
  | 'string'
  | 'comment'
  | 'class'
  | 'plain';

export interface CodeToken {
  type: TokenType;
  value: string;
}

const KEYWORDS = new Set([
  'import',
  'from',
  'as',
  'class',
  'def',
  'return',
  'for',
  'in',
  'if',
  'else',
  'elif',
  'while',
  'with',
  'not',
  'and',
  'or',
  'True',
  'False',
  'None',
  'pass',
  'break',
  'continue',
  'range',
  'len',
  'zip',
  'enumerate',
  'min',
  'max',
  'sum',
]);

const BUILTINS = new Set([
  'self',
  'super',
  'torch',
  'nn',
  'F',
  'math',
  'float',
  'int',
  'dict',
  'list',
  'tuple',
]);

export function tokenizePythonLine(line: string): CodeToken[] {
  const tokens: CodeToken[] = [];
  let i = 0;

  while (i < line.length) {
    const ch = line[i];

    // Comment to end of line
    if (ch === '#') {
      tokens.push({ type: 'comment', value: line.slice(i) });
      break;
    }

    // String literal (single or double quotes)
    if (ch === '"' || ch === "'") {
      const quote = ch;
      let j = i + 1;
      while (j < line.length && line[j] !== quote) {
        if (line[j] === '\\' && j + 1 < line.length) j += 2;
        else j += 1;
      }
      if (j < line.length) j += 1;
      tokens.push({ type: 'string', value: line.slice(i, j) });
      i = j;
      continue;
    }

    // Number literal
    if (/[0-9]/.test(ch) && (i === 0 || !/[A-Za-z0-9_]/.test(line[i - 1]))) {
      let j = i + 1;
      while (j < line.length && /[0-9._eE+-]/.test(line[j])) {
        if ((line[j] === '+' || line[j] === '-') && !/[eE]/.test(line[j - 1])) break;
        j += 1;
      }
      tokens.push({ type: 'number', value: line.slice(i, j) });
      i = j;
      continue;
    }

    // Identifier
    if (/[A-Za-z_]/.test(ch)) {
      let j = i + 1;
      while (j < line.length && /[A-Za-z0-9_]/.test(line[j])) j += 1;
      const word = line.slice(i, j);
      let type: TokenType = 'plain';
      if (KEYWORDS.has(word)) {
        type = 'keyword';
      } else if (BUILTINS.has(word)) {
        type = 'builtin';
      } else if (/^[A-Z][A-Za-z0-9_]*$/.test(word)) {
        type = 'class';
      }
      tokens.push({ type, value: word });
      i = j;
      continue;
    }

    // Plain character run
    let j = i + 1;
    while (j < line.length && !/[#"'0-9A-Za-z_]/.test(line[j])) j += 1;
    tokens.push({ type: 'plain', value: line.slice(i, j) });
    i = j;
  }

  return tokens;
}
