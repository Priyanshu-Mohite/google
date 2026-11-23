import React, { useCallback, useEffect, useState } from 'react';
import { X, CheckCircle2, Circle, Trophy, Users, BookOpen, Lightbulb, Download } from 'lucide-react';

interface Props {
  onClose: () => void;
  onShowToast: (msg: string) => void;
}

const muted: React.CSSProperties = { color: 'var(--text-muted, #8a8d89)' };
const box: React.CSSProperties = {
  border: '1px solid var(--border-subtle, #2b2f31)', borderRadius: 10, padding: 10, marginTop: 8,
  background: 'var(--bg-input, #101213)', fontSize: 12,
};
const input: React.CSSProperties = {
  flex: 1, minWidth: 0, padding: '5px 8px', borderRadius: 8, fontSize: 12, background: 'transparent', color: 'inherit',
  border: '1px solid var(--border-subtle, #2b2f31)',
};

function learnerHeaders(): Record<string, string> {
  let id = localStorage.getItem('roboforge_learner_id');
  if (!id) {
    id = Array.from(crypto.getRandomValues(new Uint8Array(12))).map((b) => b.toString(16).padStart(2, '0')).join('');
    localStorage.setItem('roboforge_learner_id', id);
  }
  const h: Record<string, string> = { 'X-Learner-Id': id, 'X-Learner-Name': localStorage.getItem('roboforge_learner_name') || 'Student' };
  const tok = localStorage.getItem('roboforge_token');
  if (tok) h.Authorization = `Bearer ${tok}`;
  return h;
}

async function api(path: string, method = 'GET') {
  const res = await fetch(`/api/${path}`, { method, headers: learnerHeaders() });
  const j = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(j.detail || res.statusText);
  return j;
}

type Tab = 'labs' | 'challenges' | 'class';

export const LabsPanel: React.FC<Props> = ({ onClose, onShowToast }) => {
  const [tab, setTab] = useState<Tab>('labs');
  const [data, setData] = useState<any>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [name, setName] = useState(localStorage.getItem('roboforge_learner_name') || '');
  const [board, setBoard] = useState<Record<string, any[]>>({});
  const [code, setCode] = useState('');
  const [newClass, setNewClass] = useState('');
  const [dash, setDash] = useState<any>(null);

  const load = useCallback(() => api('labs').then(setData).catch((e) => onShowToast(e.message)), [onShowToast]);
  useEffect(() => { load(); }, [load]);

  const loadBoards = useCallback(async () => {
    if (!data) return;
    const out: Record<string, any[]> = {};
    for (const c of data.challenges) out[c.id] = (await api(`challenges/${c.id}/leaderboard`)).entries;
    setBoard(out);
  }, [data]);
  useEffect(() => { if (tab === 'challenges') loadBoards(); }, [tab, loadBoards]);

  const run = async (fn: () => Promise<any>, after?: () => void) => {
    setBusy(true);
    try { const r = await fn(); if (r?.details || r?.detail) onShowToast(r.details || r.detail); after?.(); } catch (e: any) { onShowToast(e.message); }
    setBusy(false);
  };

  const saveName = () => { localStorage.setItem('roboforge_learner_name', name.trim() || 'Student'); onShowToast('Name saved.'); load(); };
  const prog = data?.progress || {};
  const done = data ? data.labs.filter((l: any) => prog[l.id]?.passed).length : 0;

  return (
    <div className="rf-glass-hud" style={{
      position: 'absolute', top: 64, right: 16, width: 360, zIndex: 33, padding: 14,
      color: 'var(--text-primary, #ecebe6)', maxHeight: '80vh', overflowY: 'auto',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <strong style={{ fontSize: 13 }}>Learning labs</strong>
        <button className="rf-btn" onClick={onClose} style={{ padding: 4 }}><X size={13} /></button>
      </div>
      <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
        <input style={input} placeholder="Your name (shown on leaderboards)" value={name} onChange={(e) => setName(e.target.value)} />
        <button className="rf-btn" onClick={saveName}>Save</button>
      </div>
      <div style={{ display: 'flex', gap: 6, marginTop: 8 }}>
        {([['labs', BookOpen, 'Labs'], ['challenges', Trophy, 'Challenges'], ['class', Users, 'Class']] as const).map(([k, Icon, label]) => (
          <button key={k} className={`rf-btn ${tab === k ? 'rf-btn-primary' : ''}`} style={{ flex: 1, justifyContent: 'center' }}
            onClick={() => setTab(k as Tab)}><Icon size={12} />{label}</button>
        ))}
      </div>

      {tab === 'labs' && data && (
        <>
          <div style={{ ...muted, marginTop: 8 }}>{done} of {data.labs.length} labs passed. Every grade comes from a value the simulator measured.</div>
          {data.labs.map((l: any) => {
            const p = prog[l.id];
            const isOpen = open === l.id;
            return (
              <div key={l.id} style={box}>
                <div style={{ display: 'flex', gap: 8, alignItems: 'center', cursor: 'pointer' }} onClick={() => setOpen(isOpen ? null : l.id)}>
                  {p?.passed ? <CheckCircle2 size={14} color="#22c55e" /> : <Circle size={14} color="#8a8d89" />}
                  <span style={{ fontWeight: 700, flex: 1 }}>{l.id.replace('L', '')}. {l.title}</span>
                  <span style={muted}>{l.level}</span>
                </div>
                {isOpen && (
                  <div style={{ marginTop: 6 }}>
                    <div><b>Goal:</b> {l.goal}</div>
                    <ol style={{ margin: '6px 0 6px 18px', padding: 0 }}>{l.steps.map((s: string, i: number) => <li key={i}>{s}</li>)}</ol>
                    <div style={{ ...muted, display: 'flex', gap: 6 }}><Lightbulb size={12} style={{ flexShrink: 0, marginTop: 2 }} />{l.hint}</div>
                    {p?.detail && <div style={{ marginTop: 6, color: p.passed ? '#22c55e' : 'inherit' }}>{p.passed ? 'Passed. ' : 'Last check: '}{p.detail}</div>}
                    <button className="rf-btn rf-btn-primary" style={{ width: '100%', justifyContent: 'center', marginTop: 8 }} disabled={busy}
                      onClick={() => run(async () => {
                        const r = await api(`labs/${l.id}/check`, 'POST');
                        return { details: (r.just_passed ? 'Lab passed! ' : r.passed ? 'Already passed. ' : 'Not yet. ') + r.detail };
                      }, load)}>Check my work</button>
                  </div>
                )}
              </div>
            );
          })}
        </>
      )}

      {tab === 'challenges' && data && data.challenges.map((c: any) => (
        <div key={c.id} style={box}>
          <div style={{ fontWeight: 700 }}>{c.title} <span style={muted}>({c.unit})</span></div>
          <div style={muted}>{c.rule}</div>
          <button className="rf-btn rf-btn-primary" style={{ width: '100%', justifyContent: 'center', marginTop: 6 }} disabled={busy}
            onClick={() => run(() => api(`challenges/${c.id}/submit`, 'POST'), loadBoards)}>Submit my measured score</button>
          <div style={{ marginTop: 6 }}>
            {(board[c.id] || []).slice(0, 8).map((e: any) => (
              <div key={e.learner_id} style={{ display: 'flex', justifyContent: 'space-between' }}>
                <span>{e.rank}. {e.name}</span><span>{e.value}</span>
              </div>
            ))}
            {board[c.id] && board[c.id].length === 0 && <div style={muted}>No entries yet.</div>}
          </div>
        </div>
      ))}

      {tab === 'class' && data && (
        <>
          <div style={box}>
            <div style={{ fontWeight: 700 }}>Join a class</div>
            <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
              <input style={input} placeholder="Class code" value={code} onChange={(e) => setCode(e.target.value)} />
              <button className="rf-btn" disabled={busy || !code} onClick={() => run(async () => {
                const r = await api(`classes/${encodeURIComponent(code)}/join`, 'POST'); return { details: `Joined ${r.name}.` };
              }, load)}>Join</button>
            </div>
            {data.classes.enrolled.map((c: any) => <div key={c.code} style={muted}>Enrolled: {c.name} ({c.code})</div>)}
          </div>
          <div style={box}>
            <div style={{ fontWeight: 700 }}>Teach a class</div>
            <div style={{ display: 'flex', gap: 6, marginTop: 6 }}>
              <input style={input} placeholder="Class name" value={newClass} onChange={(e) => setNewClass(e.target.value)} />
              <button className="rf-btn" disabled={busy} onClick={() => run(async () => {
                const r = await api(`classes?name=${encodeURIComponent(newClass || 'My class')}`, 'POST');
                return { details: `Class created. Share code ${r.code} with your students.` };
              }, load)}>Create</button>
            </div>
            {data.classes.teaching.map((c: any) => (
              <div key={c.code} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 6 }}>
                <span>{c.name} <b>{c.code}</b></span>
                <button className="rf-btn" onClick={() => run(async () => { setDash(await api(`classes/${c.code}/dashboard`)); })}>Dashboard</button>
              </div>
            ))}
          </div>
          {dash && (
            <div style={box}>
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <b>{dash.name}: {dash.students} students</b>
                <button className="rf-btn" style={{ padding: '2px 6px' }} title="Download CSV" onClick={async () => {
                  const res = await fetch(`/api/classes/${dash.code}/export.csv`, { headers: learnerHeaders() });
                  const url = URL.createObjectURL(await res.blob());
                  const a = document.createElement('a'); a.href = url; a.download = `class_${dash.code}.csv`; a.click(); URL.revokeObjectURL(url);
                }}><Download size={12} /></button>
              </div>
              <div style={{ overflowX: 'auto', marginTop: 6 }}>
                <table style={{ borderCollapse: 'collapse', fontSize: 11 }}>
                  <thead><tr><th style={{ textAlign: 'left', paddingRight: 6 }}>Student</th>
                    {dash.labs.map((l: any) => <th key={l.id} title={l.title} style={{ padding: '0 3px' }}>{l.id.replace('L', '')}</th>)}</tr></thead>
                  <tbody>
                    {dash.rows.map((r: any) => (
                      <tr key={r.learner_id}>
                        <td style={{ paddingRight: 6, whiteSpace: 'nowrap' }}>{r.name}{r.stuck.length ? ' (stuck)' : ''}</td>
                        {dash.labs.map((l: any) => {
                          const c = r.labs[l.id];
                          return <td key={l.id} style={{ textAlign: 'center', color: c?.passed ? '#22c55e' : c ? '#f59e0b' : '#555' }}
                            title={c ? `${c.attempts} attempt(s)` : 'not started'}>{c?.passed ? '✓' : c ? '…' : '·'}</td>;
                        })}
                      </tr>
                    ))}
                    <tr><td style={muted}>Passed</td>{dash.labs.map((l: any) => <td key={l.id} style={{ textAlign: 'center', ...muted }}>{dash.passed_per_lab[l.id]}</td>)}</tr>
                  </tbody>
                </table>
              </div>
              <div style={{ ...muted, marginTop: 4 }}>✓ passed, … tried, · not started. "Stuck" = 3+ failed checks on a lab.</div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
