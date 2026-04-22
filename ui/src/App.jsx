import { useEffect, useMemo, useState } from 'react';

const defaults = {
  batchSize: 64,
  zDim: 128,
  lr: 0.0002,
  maxMinutes: 0.1,
  datasetSize: 1024,
  outdir: 'artifacts',
};

function drawHeader(ctx, w, title, subtitle) {
  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, w, 64);
  ctx.fillStyle = '#e5e7eb';
  ctx.font = 'bold 18px Inter, Arial';
  ctx.fillText(title, 20, 30);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '14px Inter, Arial';
  ctx.fillText(subtitle, 20, 50);
}

function drawCard(ctx, x, y, w, h) {
  ctx.fillStyle = '#111827';
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 12);
  ctx.fill();
  ctx.strokeStyle = '#334155';
  ctx.stroke();
}

function drawButton(ctx, x, y, w, h, label, color = '#2563eb') {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, 8);
  ctx.fill();
  ctx.fillStyle = '#f8fafc';
  ctx.font = '13px Inter, Arial';
  ctx.fillText(label, x + 12, y + 20);
}

function drawInput(ctx, x, y, w, label, value = '') {
  ctx.fillStyle = '#94a3b8';
  ctx.font = '13px Inter, Arial';
  ctx.fillText(label, x, y - 8);
  ctx.fillStyle = '#0f172a';
  ctx.beginPath();
  ctx.roundRect(x, y, w, 32, 8);
  ctx.fill();
  ctx.strokeStyle = '#334155';
  ctx.stroke();
  if (value) {
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(value, x + 10, y + 21);
  }
}

function drawLoginScreen(ctx, w, h) {
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, w, h);
  drawHeader(ctx, w, 'MailBox Pro', 'Secure Login');
  drawCard(ctx, 120, 120, w - 240, 260);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 18px Inter, Arial';
  ctx.fillText('Sign in', 150, 165);
  drawInput(ctx, 150, 190, w - 300, 'Email', 'user@example.com');
  drawInput(ctx, 150, 245, w - 300, 'Password', '••••••••');
  drawButton(ctx, 150, 300, 140, 34, 'Login', '#2563eb');
}

function drawInboxScreen(ctx, w, h) {
  ctx.fillStyle = '#111827';
  ctx.fillRect(0, 0, w, h);
  drawHeader(ctx, w, 'MailBox Pro', 'Inbox');
  drawCard(ctx, 20, 84, 180, h - 104);
  ['Inbox', 'Starred', 'Sent', 'Drafts'].forEach((item, idx) => {
    ctx.fillStyle = idx === 0 ? '#22c55e' : '#cbd5e1';
    ctx.font = '14px Inter, Arial';
    ctx.fillText(item, 38, 120 + idx * 30);
  });
  drawCard(ctx, 220, 84, w - 240, h - 104);
  const subjects = ['Welcome to project', 'Sprint report', 'Contract review', 'Design approval'];
  subjects.forEach((s, i) => {
    ctx.fillStyle = '#e2e8f0';
    ctx.fillText(s, 240, 120 + i * 34);
    ctx.fillStyle = '#64748b';
    ctx.fillRect(240, 126 + i * 34, w - 300, 1);
  });
}

function drawEditorScreen(ctx, w, h) {
  ctx.fillStyle = '#0b1020';
  ctx.fillRect(0, 0, w, h);
  drawHeader(ctx, w, 'MailBox Pro', 'Compose / Edit Text');
  drawCard(ctx, 28, 86, w - 56, h - 106);
  drawInput(ctx, 48, 122, w - 96, 'To', 'team@company.com');
  drawInput(ctx, 48, 176, w - 96, 'Subject', 'Weekly status update');
  ctx.fillStyle = '#0f172a';
  ctx.beginPath();
  ctx.roundRect(48, 230, w - 96, h - 300, 8);
  ctx.fill();
  ctx.strokeStyle = '#334155';
  ctx.stroke();
  ctx.fillStyle = '#cbd5e1';
  ctx.font = '13px Inter, Arial';
  ctx.fillText('Hello team,', 60, 258);
  ctx.fillText('Here is the updated document and next steps...', 60, 280);
  drawButton(ctx, w - 220, h - 82, 80, 34, 'Save', '#14b8a6');
  drawButton(ctx, w - 130, h - 82, 80, 34, 'Send', '#2563eb');
}

function drawLogoutScreen(ctx, w, h) {
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, w, h);
  drawHeader(ctx, w, 'MailBox Pro', 'Session');
  drawCard(ctx, 160, 140, w - 320, 220);
  ctx.fillStyle = '#e2e8f0';
  ctx.font = 'bold 20px Inter, Arial';
  ctx.fillText('You are logged out', 200, 210);
  ctx.fillStyle = '#94a3b8';
  ctx.font = '14px Inter, Arial';
  ctx.fillText('Your changes were saved successfully.', 200, 235);
  drawButton(ctx, 200, 270, 160, 34, 'Back to login', '#a855f7');
}

function drawScenario(ctx, w, h, scenario) {
  if (scenario === 'login') return drawLoginScreen(ctx, w, h);
  if (scenario === 'inbox') return drawInboxScreen(ctx, w, h);
  if (scenario === 'editor') return drawEditorScreen(ctx, w, h);
  return drawLogoutScreen(ctx, w, h);
}

async function generateScenarioImages(perScenario, width = 768, height = 512) {
  const scenarios = ['login', 'inbox', 'editor', 'logout'];
  const out = [];
  for (const scenario of scenarios) {
    for (let i = 0; i < perScenario; i += 1) {
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) continue;
      drawScenario(ctx, width, height, scenario);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'));
      if (!blob) continue;
      out.push(new File([blob], `${scenario}_${Date.now()}_${i}.png`, { type: 'image/png' }));
    }
  }
  return out;
}

export function App() {
  const [params, setParams] = useState(defaults);
  const [demoData, setDemoData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [apiBusy, setApiBusy] = useState(false);
  const [apiBase, setApiBase] = useState('http://127.0.0.1:8000');
  const [datasetPath, setDatasetPath] = useState('');
  const [className, setClassName] = useState('ui_flow');
  const [files, setFiles] = useState([]);
  const [uploadMsg, setUploadMsg] = useState('');
  const [perScenarioCount, setPerScenarioCount] = useState(10);

  const [trainer, setTrainer] = useState('quick');
  const [dryRun, setDryRun] = useState(true);
  const [styleganKimg, setStyleganKimg] = useState(200);
  const [styleganBatch, setStyleganBatch] = useState(16);
  const [fastganIter, setFastganIter] = useState(20000);
  const [fastganImSize, setFastganImSize] = useState(256);

  const refreshSummary = async () => {
    try {
      const res = await fetch('/latest_demo.json', { cache: 'no-store' });
      if (!res.ok) throw new Error('No demo result found yet. Run the demo once.');
      const json = await res.json();
      setDemoData(json);
      setError('');
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    refreshSummary();
  }, []);

  const command = useMemo(() => {
    return `POST ${apiBase}/run-demo { trainer: ${trainer}, dataset_path: ${datasetPath || 'null'}, dry_run: ${dryRun} }`;
  }, [apiBase, trainer, datasetPath, dryRun]);

  const uploadDatasetImages = async (incomingFiles = files) => {
    if (!incomingFiles.length) {
      setUploadMsg('Select images or generate scenario images first.');
      return;
    }
    const formData = new FormData();
    formData.append('class_name', className);
    incomingFiles.forEach((f) => formData.append('files', f));

    try {
      const res = await fetch(`${apiBase}/dataset/upload`, { method: 'POST', body: formData });
      if (!res.ok) throw new Error(await res.text());
      const body = await res.json();
      setDatasetPath(body.dataset_path);
      setUploadMsg(`Uploaded ${body.uploaded} images to ${body.dataset_path}/${body.class_name}`);
    } catch (err) {
      setUploadMsg(`Upload failed: ${String(err.message || err)}`);
    }
  };

  const generateAndUploadScenarioFlow = async () => {
    setUploadMsg('Generating flow-variant UI images (login/inbox/editor/logout)...');
    const flowFiles = await generateScenarioImages(perScenarioCount, 768, 512);
    setFiles(flowFiles);
    setUploadMsg(`Generated ${flowFiles.length} flow images. Uploading...`);
    await uploadDatasetImages(flowFiles);
  };

  const runRealDemo = async () => {
    setApiBusy(true);
    setError('');
    try {
      const payload = {
        trainer,
        batch_size: params.batchSize,
        z_dim: params.zDim,
        lr: params.lr,
        max_minutes: params.maxMinutes,
        dataset_size: params.datasetSize,
        outdir: params.outdir,
        dataset_path: datasetPath || null,
        dry_run: dryRun,
        stylegan_kimg: styleganKimg,
        stylegan_batch: styleganBatch,
        fastgan_iter: fastganIter,
        fastgan_im_size: fastganImSize,
      };

      const res = await fetch(`${apiBase}/run-demo`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`API error: ${await res.text()}`);
      const body = await res.json();
      setDemoData(body.summary);
      await refreshSummary();
    } catch (err) {
      setError(String(err.message || err));
    } finally {
      setApiBusy(false);
    }
  };

  return (
    <main className="container">
      <h1>EffGAN Demo Interface (React)</h1>
      <p>Generate app-flow data and train with quick demo or GitHub-aligned StyleGAN2-ADA / FastGAN paths.</p>

      <section className="card">
        <h2>1) Build dataset from app-flow variants</h2>
        <label><span>API base URL</span><input value={apiBase} onChange={(e) => setApiBase(e.target.value)} /></label>
        <label><span>Class name</span><input value={className} onChange={(e) => setClassName(e.target.value)} /></label>
        <label><span>Images per scenario</span><input value={perScenarioCount} onChange={(e) => setPerScenarioCount(Number(e.target.value))} /></label>
        <button onClick={generateAndUploadScenarioFlow}>Generate + upload app-flow dataset</button>
        <label><span>Or select your own images</span><input type="file" multiple accept="image/*" onChange={(e) => setFiles(Array.from(e.target.files || []))} /></label>
        <button onClick={() => uploadDatasetImages()}>Upload selected images</button>
        <p>{uploadMsg}</p>
        <label><span>Dataset path</span><input value={datasetPath} onChange={(e) => setDatasetPath(e.target.value)} placeholder="/workspace/EffGAN/data/ui_dataset" /></label>
      </section>

      <section className="card">
        <h2>2) Trainer selection</h2>
        <label>
          <span>Trainer</span>
          <select value={trainer} onChange={(e) => setTrainer(e.target.value)}>
            <option value="quick">Quick (local DCGAN demo)</option>
            <option value="stylegan2ada">StyleGAN2-ADA (GitHub-aligned)</option>
            <option value="fastgan">FastGAN (GitHub-aligned)</option>
          </select>
        </label>
        <label><span>Dry run (recommended first)</span><input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} /></label>

        {trainer === 'quick' && (
          <div className="grid">
            {[
              ['batchSize', 'Batch size'],
              ['zDim', 'Latent dim'],
              ['lr', 'Learning rate'],
              ['maxMinutes', 'Max minutes'],
              ['datasetSize', 'Dataset size'],
              ['outdir', 'Output dir'],
            ].map(([key, label]) => (
              <label key={key}>
                <span>{label}</span>
                <input
                  value={params[key]}
                  onChange={(e) => setParams((p) => ({ ...p, [key]: key === 'outdir' ? e.target.value : Number(e.target.value) }))}
                />
              </label>
            ))}
          </div>
        )}

        {trainer === 'stylegan2ada' && (
          <div className="grid">
            <label><span>Output dir</span><input value={params.outdir} onChange={(e) => setParams((p) => ({ ...p, outdir: e.target.value }))} /></label>
            <label><span>Kimg</span><input value={styleganKimg} onChange={(e) => setStyleganKimg(Number(e.target.value))} /></label>
            <label><span>Batch</span><input value={styleganBatch} onChange={(e) => setStyleganBatch(Number(e.target.value))} /></label>
          </div>
        )}

        {trainer === 'fastgan' && (
          <div className="grid">
            <label><span>Output dir</span><input value={params.outdir} onChange={(e) => setParams((p) => ({ ...p, outdir: e.target.value }))} /></label>
            <label><span>Iterations</span><input value={fastganIter} onChange={(e) => setFastganIter(Number(e.target.value))} /></label>
            <label><span>Image size</span><input value={fastganImSize} onChange={(e) => setFastganImSize(Number(e.target.value))} /></label>
            <label><span>Batch size</span><input value={params.batchSize} onChange={(e) => setParams((p) => ({ ...p, batchSize: Number(e.target.value) }))} /></label>
          </div>
        )}
      </section>

      <section className="card">
        <h2>3) Run training</h2>
        <pre>{command}</pre>
        <button onClick={runRealDemo} disabled={apiBusy}>{apiBusy ? 'Running...' : 'Run via API'}</button>
        <button onClick={refreshSummary} style={{ marginLeft: 8 }}>Refresh summary</button>
      </section>

      <section className="card">
        <h2>Latest run output</h2>
        {loading && <p>Loading...</p>}
        {!loading && error && <p className="error">{error}</p>}
        {demoData && <pre>{JSON.stringify(demoData, null, 2)}</pre>}
      </section>
    </main>
  );
}
