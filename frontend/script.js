// Same-origin FastAPI. Change to an HTTPS API origin for separate hosting.
const API_URL = window.location.origin;
const $ = id => document.getElementById(id);
let queryFile = null, stream = null, previewUrl = null, busy = false;
function status(message) { $('status').textContent = message; }
function stopCamera() {
  stream?.getTracks().forEach(track => track.stop());
  stream = null; $('video').srcObject = null; $('video').hidden = true;
  $('capture').hidden = $('cancel').hidden = true;
  $('preview').hidden = !queryFile; $('placeholder').hidden = !!queryFile;
  $('search').disabled = busy || !queryFile;
}
function chooseFile(file) {
  if (!file) return;
  if (file.size > 10 * 1024 * 1024) { status('Please choose an image under 10 MB.'); return; }
  stopCamera(); queryFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file); $('preview').src = previewUrl;
  $('preview').hidden = false; $('placeholder').hidden = true;
  $('search').disabled = busy; status('Image ready to search.');
}
for (const id of ['upload','native-camera']) $(id).addEventListener('change', e => { chooseFile(e.target.files[0]); e.target.value = ''; });
$('camera').addEventListener('click', async () => {
  stopCamera();
  if (!navigator.mediaDevices?.getUserMedia) { $('native-camera').click(); return; }
  try {
    stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});
    $('video').srcObject = stream; $('video').hidden = false;
    $('preview').hidden = $('placeholder').hidden = true;
    $('capture').hidden = $('cancel').hidden = false; $('search').disabled = true;
    status('Position the clothing item in the camera.');
  } catch { stopCamera(); status('Camera unavailable or permission denied. You can upload an image instead.'); }
});
$('cancel').addEventListener('click', stopCamera);
$('capture').addEventListener('click', () => {
  const video = $('video'); if (!video.videoWidth) return;
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 1600 / Math.max(video.videoWidth,video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale); canvas.height = Math.round(video.videoHeight * scale);
  canvas.getContext('2d').drawImage(video,0,0,canvas.width,canvas.height);
  canvas.toBlob(blob => { if (blob) chooseFile(new File([blob],'camera.jpg',{type:'image/jpeg'})); },'image/jpeg',0.92);
});
window.addEventListener('pagehide',stopCamera);
async function loadCategories() {
  try {
    const response = await fetch(`${API_URL}/categories`);
    if (!response.ok) throw new Error('Could not load categories');
    const data = await response.json();
    $('category').replaceChildren(...data.categories.map(c => new Option(c === 'All' ? 'All categories' : c,c)));
  } catch { status('Could not load categories. Check that the API is running.'); }
}
$('search-form').addEventListener('submit', async e => {
  e.preventDefault(); if (!queryFile || busy) return;
  busy = true; $('search').disabled = true; $('search').textContent = 'Searching…';
  $('results-section').hidden = true; $('results').replaceChildren(); status('Analyzing your image…');
  const form = new FormData(); form.append('file',queryFile); form.append('article_type',$('category').value); form.append('metric',$('metric').value); form.append('top_k',$('top-k').value);
  try {
    const response = await fetch(`${API_URL}/search`,{method:'POST',body:form});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `Search failed (${response.status})`);
    for (const result of data.results) {
      const card = document.createElement('article'); card.className = 'result';
      const img = document.createElement('img'); img.src = new URL(result.image_url,API_URL).href; img.alt = result.articleType; img.loading = 'lazy';
      const info = document.createElement('div'); const title = document.createElement('strong'); title.textContent = `#${result.rank} · ${result.articleType}`;
      const score = document.createElement('p'); score.textContent = `${result.metric === 'euclidean' ? 'Distance' : 'Cosine similarity'}: ${Number(result.score).toFixed(3)}`;
      info.append(title,score); card.append(img,info); $('results').append(card);
    }
    $('results-section').hidden = !data.results.length;
    status(`${data.total_results} results · ${data.processing_time} seconds${data.results.length ? '' : ' · Try another category.'}`);
  } catch (error) { status(error.message || 'Unable to reach API.'); }
  finally { busy = false; $('search').disabled = !queryFile || !!stream; $('search').textContent = 'Find similar clothing'; }
});
loadCategories();
