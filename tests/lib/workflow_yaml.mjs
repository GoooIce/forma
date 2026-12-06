/**
 * Strict, zero-dependency YAML parser covering the GitHub Actions workflow subset:
 * block mappings/sequences, flow sequences/mappings, quoted/plain scalars,
 * comments, and literal/folded block scalars (|, |-, |+, >, >-, >+).
 *
 * Rejects tab indentation, duplicate mapping keys, unterminated quotes/flow
 * collections, unexpected indentation, and unparsed trailing content.
 */

function stripInlineComment(raw, lineNo) {
  let quote = null;
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote === '"') {
      if (ch === "\\") {
        if (i + 1 >= raw.length) {
          throw new SyntaxError(`Unterminated escape in double-quoted string (line ${lineNo})`);
        }
        i += 1;
      } else if (ch === '"') {
        quote = null;
      }
    } else if (quote === "'") {
      if (ch === "'" && raw[i + 1] === "'") {
        i += 1;
      } else if (ch === "'") {
        quote = null;
      }
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "#" && (i === 0 || raw[i - 1] === " " || raw[i - 1] === "\t")) {
      return raw.slice(0, i).trimEnd();
    }
  }
  if (quote !== null) {
    throw new SyntaxError(`Unterminated ${quote} string in YAML (line ${lineNo}): ${raw}`);
  }
  return raw.trimEnd();
}

function splitFlowItems(inner, lineNo) {
  const items = [];
  let cur = "";
  let depth = 0;
  let quote = null;
  for (let i = 0; i < inner.length; i += 1) {
    const ch = inner[i];
    if (quote === '"') {
      cur += ch;
      if (ch === "\\" && i + 1 < inner.length) {
        i += 1;
        cur += inner[i];
      } else if (ch === '"') {
        quote = null;
      }
    } else if (quote === "'") {
      cur += ch;
      if (ch === "'" && inner[i + 1] === "'") {
        i += 1;
        cur += inner[i];
      } else if (ch === "'") {
        quote = null;
      }
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      cur += ch;
    } else if (ch === "[" || ch === "{") {
      depth += 1;
      cur += ch;
    } else if (ch === "]" || ch === "}") {
      depth -= 1;
      if (depth < 0) {
        throw new SyntaxError(`Unexpected '${ch}' in flow collection (line ${lineNo})`);
      }
      cur += ch;
    } else if (ch === "," && depth === 0) {
      items.push(cur.trim());
      cur = "";
    } else {
      cur += ch;
    }
  }
  if (quote !== null) {
    throw new SyntaxError(`Unterminated ${quote} quote in flow collection (line ${lineNo})`);
  }
  if (depth !== 0) {
    throw new SyntaxError(`Unterminated nested flow collection (line ${lineNo})`);
  }
  if (cur.trim() !== "") {
    items.push(cur.trim());
  }
  return items;
}

function findColonIndex(text) {
  let quote = null;
  let depth = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote === '"') {
      if (ch === "\\") i += 1;
      else if (ch === '"') quote = null;
    } else if (quote === "'") {
      if (ch === "'" && text[i + 1] === "'") i += 1;
      else if (ch === "'") quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "[" || ch === "{") {
      depth += 1;
    } else if (ch === "]" || ch === "}") {
      depth = Math.max(0, depth - 1);
    } else if (ch === ":" && depth === 0) {
      const next = text[i + 1];
      if (next === undefined || next === " " || next === "\t") {
        return i;
      }
    }
  }
  return -1;
}

function setUniqueKey(obj, key, value, lineNo) {
  if (Object.prototype.hasOwnProperty.call(obj, key)) {
    throw new SyntaxError(`Duplicate YAML mapping key '${key}' (line ${lineNo})`);
  }
  obj[key] = value;
}

function parseScalar(rawValue, lineNo) {
  const val = stripInlineComment(rawValue, lineNo).trim();
  if (val === "" || val === "null" || val === "~") return null;
  if (val === "true") return true;
  if (val === "false") return false;
  if (/^-?\d+(\.\d+)?$/.test(val)) return Number(val);
  if (val.startsWith('"')) {
    if (!val.endsWith('"') || val.length < 2) {
      throw new SyntaxError(`Unterminated double-quoted string (line ${lineNo}): ${val}`);
    }
    return JSON.parse(val);
  }
  if (val.startsWith("'")) {
    if (!val.endsWith("'") || val.length < 2) {
      throw new SyntaxError(`Unterminated single-quoted string (line ${lineNo}): ${val}`);
    }
    return val.slice(1, -1).replace(/''/g, "'");
  }
  if (val.startsWith("[")) {
    if (!val.endsWith("]")) {
      throw new SyntaxError(`Unterminated flow sequence (line ${lineNo}): ${val}`);
    }
    const inner = val.slice(1, -1).trim();
    if (!inner) return [];
    return splitFlowItems(inner, lineNo).map((item) => parseScalar(item, lineNo));
  }
  if (val.startsWith("{")) {
    if (!val.endsWith("}")) {
      throw new SyntaxError(`Unterminated flow mapping (line ${lineNo}): ${val}`);
    }
    const inner = val.slice(1, -1).trim();
    const obj = {};
    if (!inner) return obj;
    for (const entry of splitFlowItems(inner, lineNo)) {
      const colon = findColonIndex(entry);
      if (colon === -1) {
        throw new SyntaxError(`Invalid flow mapping entry (line ${lineNo}): ${entry}`);
      }
      const key = String(parseScalar(entry.slice(0, colon), lineNo));
      setUniqueKey(obj, key, parseScalar(entry.slice(colon + 1), lineNo), lineNo);
    }
    return obj;
  }
  return val;
}

export function parseWorkflowYaml(source) {
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  let idx = 0;

  function countIndent(line, maxSpaces = Infinity) {
    let n = 0;
    while (n < line.length && n < maxSpaces && line[n] === " ") {
      n += 1;
    }
    if (n < maxSpaces && line[n] === "\t") {
      throw new SyntaxError(`Tab indentation is not allowed in YAML (line ${idx + 1})`);
    }
    return n;
  }

  function skipEmptyAndComments() {
    while (idx < lines.length) {
      const line = lines[idx];
      if (line.trim() === "") {
        idx += 1;
        continue;
      }
      const indent = countIndent(line);
      if (line[indent] === "#") {
        idx += 1;
        continue;
      }
      break;
    }
  }

  function parseBlockScalar(parentIndent, header) {
    const folded = header.startsWith(">");
    const chomp = header.includes("-") ? "strip" : header.includes("+") ? "keep" : "clip";
    const collected = [];
    let blockIndent = null;

    while (idx < lines.length) {
      const line = lines[idx];
      if (line.trim() === "") {
        collected.push("");
        idx += 1;
        continue;
      }
      const indent = countIndent(line, blockIndent ?? Infinity);
      if (indent <= parentIndent) break;
      if (blockIndent === null) blockIndent = indent;
      if (indent < blockIndent) break;
      collected.push(line.slice(blockIndent));
      idx += 1;
    }

    let trailingBlanks = 0;
    while (collected.length > 0 && collected[collected.length - 1] === "") {
      collected.pop();
      trailingBlanks += 1;
    }

    let text;
    if (folded) {
      let out = "";
      for (let i = 0; i < collected.length; i += 1) {
        if (collected[i] === "") {
          out += "\n";
        } else {
          if (i > 0 && collected[i - 1] !== "") {
            out += " ";
          }
          out += collected[i];
        }
      }
      text = out;
    } else {
      text = collected.join("\n");
    }

    if (chomp === "keep") {
      text += "\n".repeat(trailingBlanks + (collected.length > 0 ? 1 : 0));
    } else if (chomp === "clip" && collected.length > 0) {
      text += "\n";
    }
    return text;
  }

  function parseNode(minIndent) {
    skipEmptyAndComments();
    if (idx >= lines.length) return null;
    const indent = countIndent(lines[idx]);
    if (indent < minIndent) return null;
    const content = lines[idx].slice(indent);
    if (content === "-" || content.startsWith("- ")) {
      return parseSequence(indent);
    }
    return parseMapping(indent);
  }

  function parseKeyValue(valPart, keyIndent, lineNo) {
    const cleaned = stripInlineComment(valPart, lineNo).trim();
    if (cleaned === "") {
      skipEmptyAndComments();
      if (idx >= lines.length) return null;
      const nextIndent = countIndent(lines[idx]);
      if (nextIndent > keyIndent) {
        return parseNode(nextIndent);
      }
      const nextContent = lines[idx].slice(nextIndent);
      if (nextIndent === keyIndent && (nextContent === "-" || nextContent.startsWith("- "))) {
        return parseSequence(nextIndent);
      }
      return null;
    }
    if (/^[|>][+-]?$/.test(cleaned)) {
      return parseBlockScalar(keyIndent, cleaned);
    }
    return parseScalar(cleaned, lineNo);
  }

  function parseMappingInto(obj, mapIndent) {
    while (idx < lines.length) {
      skipEmptyAndComments();
      if (idx >= lines.length) break;
      const lineNo = idx + 1;
      const indent = countIndent(lines[idx]);
      if (indent < mapIndent) break;
      if (indent > mapIndent) {
        throw new SyntaxError(
          `Unexpected indentation (${indent} > ${mapIndent}) at line ${lineNo}`
        );
      }
      const content = lines[idx].slice(indent);
      if (content === "-" || content.startsWith("- ")) break;
      const colon = findColonIndex(content);
      if (colon === -1) {
        throw new SyntaxError(`Expected mapping 'key: value' at line ${lineNo}: ${lines[idx]}`);
      }
      const key = String(parseScalar(content.slice(0, colon), lineNo));
      const valPart = content.slice(colon + 1).trim();
      idx += 1;
      const value = parseKeyValue(valPart, mapIndent, lineNo);
      setUniqueKey(obj, key, value, lineNo);
    }
  }

  function parseMapping(mapIndent) {
    const obj = {};
    parseMappingInto(obj, mapIndent);
    return obj;
  }

  function parseSequence(seqIndent) {
    const arr = [];
    while (idx < lines.length) {
      skipEmptyAndComments();
      if (idx >= lines.length) break;
      const lineNo = idx + 1;
      const indent = countIndent(lines[idx]);
      if (indent < seqIndent) break;
      if (indent > seqIndent) {
        throw new SyntaxError(
          `Unexpected sequence indentation (${indent} > ${seqIndent}) at line ${lineNo}`
        );
      }
      const content = lines[idx].slice(indent);
      if (!(content === "-" || content.startsWith("- "))) break;

      const rest = content.slice(1).trimStart();
      const itemIndent = indent + (content.length - rest.length);
      idx += 1;

      if (rest === "" || rest.startsWith("#")) {
        arr.push(parseNode(seqIndent + 1));
        continue;
      }

      const cleanedRest = stripInlineComment(rest, lineNo).trim();
      if (/^[|>][+-]?$/.test(cleanedRest)) {
        arr.push(parseBlockScalar(seqIndent, cleanedRest));
        continue;
      }

      const colon = findColonIndex(rest);
      if (colon !== -1) {
        const obj = {};
        const key = String(parseScalar(rest.slice(0, colon), lineNo));
        const valPart = rest.slice(colon + 1).trim();
        setUniqueKey(obj, key, parseKeyValue(valPart, itemIndent, lineNo), lineNo);
        parseMappingInto(obj, itemIndent);
        arr.push(obj);
      } else {
        arr.push(parseScalar(rest, lineNo));
      }
    }
    return arr;
  }

  const root = parseNode(0);
  skipEmptyAndComments();
  if (idx !== lines.length) {
    throw new SyntaxError(`Unexpected trailing YAML content at line ${idx + 1}: ${lines[idx]}`);
  }
  return root;
}
