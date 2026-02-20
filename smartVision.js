// smartVision.js — Unminified
(async () => {
  if(window.__smartVisionActive) return;
  window.__smartVisionActive = true;

  // Load TensorFlow.js and MobileNet
  const loadScript = url => new Promise(r => {
    const s = document.createElement('script');
    s.src = url;
    s.onload = r;
    document.head.appendChild(s);
  });
  await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.11.0/dist/tf.min.js');
  await loadScript('https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@4.3.0/dist/mobilenet.min.js');

  // Create UI
  const style = document.createElement('style');
  style.innerHTML = `
    #visionOverlay {
      position: fixed;
      top: 0; left: 0;
      width: 100vw; height: 100vh;
      z-index: 999999;
      background: black;
    }
    #visionCanvas {
      position: absolute;
      top: 0; left: 0;
      width: 100vw; height: 100vh;
      object-fit: cover;
      transform: scaleX(-1);
    }
    #crosshair {
      position: fixed;
      top: 50%; left: 50%;
      width: 50px; height: 50px;
      margin: -25px 0 0 -25px;
      border: 2px solid red;
      pointer-events: none;
    }
    #labelDisplay {
      position: fixed;
      top: 10px; left: 10px;
      color: white;
      background: rgba(0,0,0,0.7);
      padding: 6px 10px;
      font-family: sans-serif;
      z-index: 1000001;
    }
    #visionCounter {
      position: fixed;
      top: 10px; right: 10px;
      color: white;
      background: rgba(0,0,0,0.7);
      padding: 6px 10px;
      font-family: sans-serif;
      z-index: 1000001;
    }
  `;
  document.head.appendChild(style);

  const overlay = document.createElement('div');
  overlay.id = 'visionOverlay';
  document.body.appendChild(overlay);

  const labelDisplay = document.createElement('div');
  labelDisplay.id = 'labelDisplay';
  labelDisplay.textContent = 'Loading model...';
  overlay.appendChild(labelDisplay);

  const counter = document.createElement('div');
  counter.id = 'visionCounter';
  overlay.appendChild(counter);

  const crosshair = document.createElement('div');
  crosshair.id = 'crosshair';
  overlay.appendChild(crosshair);

  const video = document.createElement('video');
  video.autoplay = true;
  video.style.display = 'none';
  overlay.appendChild(video);

  const canvas = document.createElement('canvas');
  canvas.id = 'visionCanvas';
  overlay.appendChild(canvas);
  const ctx = canvas.getContext('2d');

  // Camera
  const stream = await navigator.mediaDevices.getUserMedia({video:true});
  video.srcObject = stream;
  await new Promise(r => video.onloadedmetadata = r);
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  // Load MobileNet
  const model = await mobilenet.load();

  // Memory for custom labels
  let memory = JSON.parse(localStorage.getItem('smartVisionLabels') || '{}');
  function updateCounter() {
    counter.textContent = 'Known: ' + Object.keys(memory).length;
  }
  updateCounter();

  let lastPrediction = null;

  async function scanLoop() {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Grab 224x224 pixels from center crosshair for AI
    const cx = Math.floor(canvas.width/2 - 112);
    const cy = Math.floor(canvas.height/2 - 112);
    const patch = ctx.getImageData(cx, cy, 224, 224);

    const tensor = tf.browser.fromPixels(patch).expandDims(0).toFloat().div(127).sub(1);
    const preds = await model.classify(tensor);
    tensor.dispose();

    const top = preds[0];
    lastPrediction = top;

    const key = top.className.toLowerCase();
    const known = memory[key];

    if(known && top.probability > 0.6) {
      labelDisplay.textContent = 'Detected: ' + memory[key];
    } else if(top.probability > 0.6) {
      labelDisplay.textContent = 'Detected: ' + top.className;
    } else {
      labelDisplay.textContent = 'Unknown - click to label';
    }

    requestAnimationFrame(scanLoop);
  }
  scanLoop();

  // Click to label unknown object
  overlay.onclick = () => {
    if(!lastPrediction) return;
    const key = lastPrediction.className.toLowerCase();
    if(memory[key] && lastPrediction.probability > 0.6) return;

    const name = prompt('Name this object:');
    if(name) {
      memory[key] = name.trim();
      localStorage.setItem('smartVisionLabels', JSON.stringify(memory));
      updateCounter();
      labelDisplay.textContent = 'Learned: ' + name.trim();
    }
  };

})();
