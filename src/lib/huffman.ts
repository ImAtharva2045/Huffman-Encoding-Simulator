export type SymbolProb = { symbol: string; p: number; freq?: number }

export type HuffmanNode =
  | { kind: 'leaf'; symbol: string; weight: number }
  | { kind: 'internal'; weight: number; left: HuffmanNode; right: HuffmanNode }

export type MergeStep = {
  index: number
  left: { label: string; weight: number }
  right: { label: string; weight: number }
  mergedWeight: number
}

export type HuffmanBuildResult = {
  symbols: SymbolProb[]
  root: HuffmanNode | null
  codebook: Record<string, string>
  merges: MergeStep[]
}

function isFiniteNumber(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n)
}

function nodeLabel(n: HuffmanNode): string {
  if (n.kind === 'leaf') return n.symbol
  return '•'
}

function stableSortNodes(nodes: HuffmanNode[]): HuffmanNode[] {
  // Deterministic ordering: weight asc, then leaf before internal, then symbol asc.
  return [...nodes].sort((a, b) => {
    if (a.weight !== b.weight) return a.weight - b.weight
    if (a.kind !== b.kind) return a.kind === 'leaf' ? -1 : 1
    if (a.kind === 'leaf' && b.kind === 'leaf') return a.symbol.localeCompare(b.symbol)
    return 0
  })
}

export function buildFromProbabilities(input: SymbolProb[]): HuffmanBuildResult {
  const symbols = input
    .map((s) => ({ symbol: s.symbol, p: s.p }))
    .filter((s) => s.symbol.length > 0 && isFiniteNumber(s.p) && s.p > 0)

  // Combine duplicates by summing probabilities (keeps UI forgiving).
  const combined = new Map<string, number>()
  for (const s of symbols) combined.set(s.symbol, (combined.get(s.symbol) ?? 0) + s.p)

  const probs: SymbolProb[] = [...combined.entries()]
    .map(([symbol, p]) => ({ symbol, p }))
    .sort((a, b) => b.p - a.p || a.symbol.localeCompare(b.symbol))

  const total = probs.reduce((acc, s) => acc + s.p, 0)
  const EPS = 1e-6
  if (!Number.isFinite(total) || total <= 0) throw new Error('Probabilities must be positive numbers.')
  if (Math.abs(total - 1) > EPS) {
    throw new Error(`Probabilities must sum to 1. Current sum = ${total}.`)
  }

  return buildFromWeightedSymbols(probs.map((s) => ({ symbol: s.symbol, weight: s.p })), probs)
}

export function buildFromText(sourceText: string): HuffmanBuildResult {
  const counts = new Map<string, number>()
  for (const ch of sourceText) counts.set(ch, (counts.get(ch) ?? 0) + 1)

  const entries = [...counts.entries()]
    .map(([symbol, freq]) => ({ symbol, freq }))
    .sort((a, b) => b.freq - a.freq || a.symbol.localeCompare(b.symbol))

  const total = entries.reduce((acc, s) => acc + s.freq, 0)
  const symbols: SymbolProb[] =
    total > 0 ? entries.map((s) => ({ symbol: s.symbol, freq: s.freq, p: s.freq / total })) : []

  return buildFromWeightedSymbols(
    symbols.map((s) => ({ symbol: s.symbol, weight: s.p })),
    symbols,
  )
}

function buildFromWeightedSymbols(
  weighted: { symbol: string; weight: number }[],
  symbols: SymbolProb[],
): HuffmanBuildResult {
  const merges: MergeStep[] = []
  const nodes: HuffmanNode[] = weighted.map((s) => ({
    kind: 'leaf',
    symbol: s.symbol,
    weight: s.weight,
  }))

  if (nodes.length === 0) {
    return { symbols, root: null, codebook: {}, merges }
  }

  // Special-case single symbol: give it code "0".
  if (nodes.length === 1) {
    const only = nodes[0]
    if (only.kind !== 'leaf') return { symbols, root: only, codebook: {}, merges }
    return { symbols, root: only, codebook: { [only.symbol]: '0' }, merges }
  }

  let pool = stableSortNodes(nodes)
  let step = 1
  while (pool.length > 1) {
    const left = pool.shift()!
    const right = pool.shift()!
    const merged: HuffmanNode = {
      kind: 'internal',
      weight: left.weight + right.weight,
      left,
      right,
    }

    merges.push({
      index: step++,
      left: { label: nodeLabel(left), weight: left.weight },
      right: { label: nodeLabel(right), weight: right.weight },
      mergedWeight: merged.weight,
    })

    pool = stableSortNodes([...pool, merged])
  }

  const root = pool[0]
  const codebook: Record<string, string> = {}
  buildCodes(root, '', codebook)

  return { symbols, root, codebook, merges }
}

function buildCodes(node: HuffmanNode, prefix: string, out: Record<string, string>) {
  if (node.kind === 'leaf') {
    out[node.symbol] = prefix.length ? prefix : '0'
    return
  }
  buildCodes(node.left, `${prefix}0`, out)
  buildCodes(node.right, `${prefix}1`, out)
}

export function encode(message: string, codebook: Record<string, string>): string {
  let bits = ''
  for (const ch of message) {
    const code = codebook[ch]
    if (code == null) throw new Error(`Unknown symbol: ${JSON.stringify(ch)}`)
    bits += code
  }
  return bits
}

export function parseProbabilityLines(raw: string): SymbolProb[] {
  const lines = raw
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0)

  const out: SymbolProb[] = []
  for (const line of lines) {
    const parts = line.split(/\s+/)
    if (parts.length < 2) continue
    const symbol = parts[0]
    const p = Number(parts[1])
    if (!symbol || !Number.isFinite(p)) continue
    out.push({ symbol, p })
  }
  return out
}

export function parseCodebookLines(raw: string): Record<string, string> {
  const lines = raw
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0)

  const out: Record<string, string> = {}
  for (const line of lines) {
    const parts = line.split(/\s+/)
    if (parts.length < 2) continue
    const symbol = parts[0]
    const code = parts[1]
    if (!symbol || !/^[01]+$/.test(code)) continue
    out[symbol] = code
  }
  return out
}

export function decode(bitstream: string, codebook: Record<string, string>): string {
  const clean = bitstream.replace(/\s+/g, '')
  if (clean.length === 0) return ''
  if (!/^[01]+$/.test(clean)) throw new Error('Bitstream must contain only 0s and 1s.')

  const trie = buildDecodeTrie(codebook)
  let out = ''
  let node: DecodeTrieNode | null = trie
  for (let i = 0; i < clean.length; i++) {
    const bit = clean[i]
    node = bit === '0' ? node?.zero ?? null : node?.one ?? null
    if (!node) throw new Error('Bitstream does not match the codebook.')
    if (node.symbol != null) {
      out += node.symbol
      node = trie
    }
  }

  if (node !== trie) throw new Error('Bitstream ended mid-code (incomplete final symbol).')
  return out
}

type DecodeTrieNode = {
  symbol?: string
  zero?: DecodeTrieNode
  one?: DecodeTrieNode
}

function buildDecodeTrie(codebook: Record<string, string>): DecodeTrieNode {
  const root: DecodeTrieNode = {}
  for (const [symbol, code] of Object.entries(codebook)) {
    let cur = root
    for (let i = 0; i < code.length; i++) {
      const bit = code[i]
      if (bit === '0') cur.zero = cur.zero ?? {}
      else cur.one = cur.one ?? {}
      cur = bit === '0' ? cur.zero! : cur.one!
      if (cur.symbol != null && i < code.length - 1) {
        // Existing symbol is a prefix of this code.
        throw new Error('Invalid codebook: not prefix-free.')
      }
    }
    if (cur.zero || cur.one) throw new Error('Invalid codebook: code is a prefix of another.')
    cur.symbol = symbol
  }
  return root
}

export function entropy(symbols: SymbolProb[]): number {
  // H = - Σ p log2 p
  let h = 0
  for (const s of symbols) {
    if (!isFiniteNumber(s.p) || s.p <= 0) continue
    h += -s.p * Math.log2(s.p)
  }
  return h
}

export function avgBitsPerSymbol(symbols: SymbolProb[], codebook: Record<string, string>): number {
  let avg = 0
  for (const s of symbols) {
    const code = codebook[s.symbol]
    if (!code) continue
    avg += s.p * code.length
  }
  return avg
}

