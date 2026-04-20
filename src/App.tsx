import { useMemo, useState } from 'react'
import './App.css'
import {
  avgBitsPerSymbol,
  buildFromProbabilities,
  entropy,
  parseProbabilityLines,
  type HuffmanNode,
  type SymbolProb,
} from './lib/huffman'

const DEFAULT_INPUT = ['A 0.35', 'B 0.20', 'C 0.20', 'D 0.15', 'E 0.10'].join('\n')

function clamp01(n: number) {
  return Math.max(0, Math.min(1, n))
}

function fmt(n: number) {
  if (!Number.isFinite(n)) return '—'
  if (Math.abs(n) >= 1000) return n.toFixed(0)
  return n.toFixed(4).replace(/0+$/, '').replace(/\.$/, '')
}

type LayoutNode = {
  id: string
  kind: HuffmanNode['kind']
  symbol?: string
  weight: number
  depth: number
  x: number
  y: number
  leftId?: string
  rightId?: string
  parentId?: string
  edgeBit?: '0' | '1'
}

function buildLayout(root: HuffmanNode) {
  const nodes: LayoutNode[] = []
  let idCounter = 0
  const leafOrder: LayoutNode[] = []

  const makeId = () => `n${idCounter++}`

  function walk(n: HuffmanNode, depth: number, parentId?: string, edgeBit?: '0' | '1'): string {
    const id = makeId()
    const base: LayoutNode = {
      id,
      kind: n.kind,
      symbol: n.kind === 'leaf' ? n.symbol : undefined,
      weight: n.weight,
      depth,
      x: 0,
      y: 0,
      parentId,
      edgeBit,
    }
    nodes.push(base)

    if (n.kind === 'leaf') {
      leafOrder.push(base)
      return id
    }

    base.leftId = walk(n.left, depth + 1, id, '0')
    base.rightId = walk(n.right, depth + 1, id, '1')
    return id
  }

  walk(root, 0)

  // X positioning: leaves evenly spaced, internals centered above children.
  const leafGap = 110
  for (let i = 0; i < leafOrder.length; i++) leafOrder[i].x = i * leafGap

  const byId = new Map(nodes.map((n) => [n.id, n]))
  function computeX(id: string): number {
    const n = byId.get(id)!
    if (n.kind === 'leaf') return n.x
    const lx = computeX(n.leftId!)
    const rx = computeX(n.rightId!)
    n.x = (lx + rx) / 2
    return n.x
  }

  computeX(nodes[0].id)

  const depthGap = 72
  for (const n of nodes) n.y = n.depth * depthGap

  const maxX = Math.max(...nodes.map((n) => n.x))
  const maxY = Math.max(...nodes.map((n) => n.y))
  return { nodes, byId, width: maxX + 1, height: maxY + 1 }
}

function pathToRoot(selectedId: string, byId: Map<string, LayoutNode>) {
  const set = new Set<string>()
  let cur: LayoutNode | undefined = byId.get(selectedId)
  while (cur) {
    set.add(cur.id)
    cur = cur.parentId ? byId.get(cur.parentId) : undefined
  }
  return set
}

function HuffmanTreeViz({
  root,
  selectedSymbol,
  onSelectSymbol,
}: {
  root: HuffmanNode | null
  selectedSymbol: string | null
  onSelectSymbol: (sym: string) => void
}) {
  if (!root) return <div className="muted">Build codes to see steps.</div>

  const layout = buildLayout(root)
  const selectedLeaf = selectedSymbol
    ? layout.nodes.find((n) => n.kind === 'leaf' && n.symbol === selectedSymbol)
    : undefined
  const pathSet = selectedLeaf ? pathToRoot(selectedLeaf.id, layout.byId) : new Set<string>()

  const pad = 20
  const vbW = layout.width + pad * 2
  const vbH = layout.height + pad * 2

  return (
    <div className="vizWrap" role="img" aria-label="Huffman build tree">
      <svg viewBox={`0 0 ${vbW} ${vbH}`} className="viz">
        <g transform={`translate(${pad}, ${pad})`}>
          {layout.nodes
            .filter((n) => n.parentId)
            .map((child) => {
              const parent = layout.byId.get(child.parentId!)!
              const onPath = pathSet.has(child.id) && pathSet.has(parent.id)
              return (
                <g key={`${parent.id}-${child.id}`}>
                  <line
                    x1={parent.x}
                    y1={parent.y + 18}
                    x2={child.x}
                    y2={child.y - 18}
                    className={onPath ? 'vizEdge on' : 'vizEdge'}
                  />
                  <text
                    x={(parent.x + child.x) / 2}
                    y={(parent.y + child.y) / 2 - 6}
                    textAnchor="middle"
                    className={onPath ? 'vizBit on' : 'vizBit'}
                  >
                    {child.edgeBit}
                  </text>
                </g>
              )
            })}

          {layout.nodes.map((n) => {
            const isLeaf = n.kind === 'leaf'
            const isSelected = isLeaf && selectedSymbol === n.symbol
            const onPath = pathSet.has(n.id)
            return (
              <g
                key={n.id}
                transform={`translate(${n.x}, ${n.y})`}
                className={isSelected ? 'vizNode selected' : onPath ? 'vizNode on' : 'vizNode'}
                onClick={() => {
                  if (isLeaf && n.symbol) onSelectSymbol(n.symbol)
                }}
                role={isLeaf ? 'button' : undefined}
                aria-label={isLeaf ? `Select symbol ${n.symbol}` : undefined}
                tabIndex={isLeaf ? 0 : undefined}
              >
                <rect x={-36} y={-18} width={72} height={36} rx={10} ry={10} className="vizRect" />
                <text x={0} y={-2} textAnchor="middle" className="vizSym">
                  {isLeaf ? n.symbol : '•'}
                </text>
                <text x={0} y={13} textAnchor="middle" className="vizW">
                  {fmt(n.weight)}
                </text>
              </g>
            )
          })}
        </g>
      </svg>
    </div>
  )
}

export default function App() {
  const [raw, setRaw] = useState('')
  const [error, setError] = useState<string>('')
  const [builtSymbols, setBuiltSymbols] = useState<SymbolProb[]>([])
  const [selectedSymbol, setSelectedSymbol] = useState<string | null>(null)

  const liveParsed = useMemo(() => parseProbabilityLines(raw), [raw])
  const liveSum = useMemo(() => liveParsed.reduce((a, s) => a + s.p, 0), [liveParsed])
  const EPS = 1e-6
  const canBuild = liveParsed.length >= 2 && Number.isFinite(liveSum) && Math.abs(liveSum - 1) <= EPS

  const build = useMemo(() => {
    try {
      return buildFromProbabilities(builtSymbols)
    } catch (e) {
      return { symbols: [], root: null, codebook: {}, merges: [] }
    }
  }, [builtSymbols])

  const stats = useMemo(() => {
    const h = entropy(build.symbols)
    const avg = avgBitsPerSymbol(build.symbols, build.codebook)
    const eff = avg > 0 ? clamp01(h / avg) : NaN
    return { entropy: h, avgBits: avg, efficiency: eff }
  }, [build.symbols, build.codebook])

  const sortedSymbols = useMemo(() => {
    const byP = [...build.symbols].sort((a, b) => b.p - a.p || a.symbol.localeCompare(b.symbol))
    return byP
  }, [build.symbols])

  const selectedCode = selectedSymbol ? build.codebook[selectedSymbol] : undefined
  const hasTie = useMemo(() => {
    const ps = [...build.symbols].map((s) => s.p).sort((a, b) => a - b)
    for (let i = 1; i < ps.length; i++) {
      if (Math.abs(ps[i] - ps[i - 1]) <= EPS) return true
    }
    return false
  }, [build.symbols])

  return (
    <div className="page">
      <header className="header">
        <div className="brand">
          <div className="titleRow">
            <div className="badge">ITC-IA II : Batch A3</div>
            <h1>Huffman Encoding Simulator</h1>
          </div>
        </div>
      </header>

      <main className="grid">
        <section className="card">
          <h2>01 Symbols &amp; Probabilities</h2>
          <div className="field">
            <label className="label">Input</label>
            <textarea
              className="textarea mono"
              value={raw}
              onChange={(e) => {
                setRaw(e.target.value)
                setError('')
              }}
              placeholder={DEFAULT_INPUT}
              rows={9}
              spellCheck={false}
            />
            <div className="hint">Format: one per line → SYMBOL PROBABILITY (example: A 0.35).</div>
            <div className="sumLine">
              <div className="sumLeft">
                <span className="muted">Valid symbols:</span> <span className="mono">{liveParsed.length}</span>
              </div>
              <div className="sumRight">
                <span className="muted">Sum =</span>{' '}
                <span className={canBuild ? 'sumBadge ok mono' : 'sumBadge bad mono'}>{raw.trim().length ? fmt(liveSum) : '—'}</span>
              </div>
            </div>
            {!canBuild && raw.trim().length ? (
              <div className="sumMsg">Sum must be exactly 1.0000 to build codes.</div>
            ) : null}
          </div>

          <div className="actions">
            <button
              type="button"
              className="btn"
              onClick={() => {
                setRaw('')
                setBuiltSymbols([])
                setSelectedSymbol(null)
                setError('')
              }}
            >
              Clear
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setRaw(DEFAULT_INPUT)
                setError('')
              }}
            >
              Use sample
            </button>
            <button
              type="button"
              className="btn primary"
              disabled={!canBuild}
              onClick={() => {
                const parsed = parseProbabilityLines(raw)
                if (parsed.length < 2) {
                  setError('Enter at least 2 symbols with probabilities.')
                  return
                }
                const sum = parsed.reduce((a, s) => a + s.p, 0)
                if (!Number.isFinite(sum) || sum <= 0) {
                  setError('Probabilities must be positive numbers.')
                  return
                }
                if (Math.abs(sum - 1) > EPS) {
                  setError(`Probabilities must sum to 1. Current sum = ${fmt(sum)}.`)
                  return
                }
                setBuiltSymbols(parsed)
                setSelectedSymbol(null)
                setError('')
              }}
            >
              Build codes
            </button>
            {error ? <div className="error">{error}</div> : null}
          </div>
        </section>

        <section className="card">
          <h2>02 Build Steps</h2>
          <div className="hint">Click a symbol to highlight its backtracking path (0/1) and see its codeword.</div>
          <div className="spacer" />
          <HuffmanTreeViz
            root={build.root}
            selectedSymbol={selectedSymbol}
            onSelectSymbol={(sym) => setSelectedSymbol(sym)}
          />
          <div className="codeLine">
            <div className="label">Selected</div>
            <div className="mono">
              {selectedSymbol ? (
                <>
                  {selectedSymbol} → <span className="codeChip">{selectedCode ?? '—'}</span>
                </>
              ) : (
                <span className="muted">None</span>
              )}
            </div>
          </div>
        </section>

        <section className="card">
          <h2>03 Final Codewords</h2>
          <div className="tableWrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Probability</th>
                  <th>Code</th>
                  <th>Length</th>
                </tr>
              </thead>
              <tbody>
                {sortedSymbols.length ? (
                  sortedSymbols.map((s) => (
                    <tr
                      key={s.symbol}
                      className={selectedSymbol === s.symbol ? 'rowSelected' : undefined}
                      onClick={() => setSelectedSymbol(s.symbol)}
                    >
                      <td className="mono">{s.symbol === ' ' ? <span className="muted">␠</span> : s.symbol}</td>
                      <td className="mono">{fmt(s.p)}</td>
                      <td className="mono">{build.codebook[s.symbol] ?? '—'}</td>
                      <td className="mono">{build.codebook[s.symbol]?.length ?? '—'}</td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td colSpan={4} className="muted">
                      —
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
          {sortedSymbols.length && hasTie ? (
            <div className="tieNote">
              Note: some probabilities are equal, so multiple valid Huffman codebooks may exist. Your results are still correct.
            </div>
          ) : null}
        </section>

        <section className="card">
          <h2>04 Metrics</h2>
          <div className="stats">
            <div className="stat">
              <div className="statK">Entropy (H)</div>
              <div className="statV mono">{sortedSymbols.length ? fmt(stats.entropy) : '—'}</div>
            </div>
            <div className="stat">
              <div className="statK">Average length (L̄)</div>
              <div className="statV mono">{sortedSymbols.length ? fmt(stats.avgBits) : '—'}</div>
            </div>
            <div className="stat">
              <div className="statK">Efficiency (H / L̄)</div>
              <div className="statV mono">
                {sortedSymbols.length && Number.isFinite(stats.efficiency) ? `${fmt(stats.efficiency * 100)}%` : '—'}
              </div>
            </div>
          </div>
        </section>
      </main>
    </div>
  )
}
