import { FilesetResolver, HandLandmarker, DrawingUtils } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
const $=id=>document.getElementById(id);
const video=$("video"),canvas=$("canvas"),ctx=canvas.getContext("2d");
const PREDICTION_INTERVAL_MS=120,REQUIRED_STABLE_PREDICTIONS=2;
let stream=null,landmarker=null,drawing=null,running=false,raf=null,lastVideoTime=-1,trackingEpoch=0,hadTrackedHands=false,predictionController=null,language="en",capturing=false,samples=[],lastSent=0,lastLabel="",stable=0,lastAppend=0,modelTrained=null,lastCaptureAt=0,detectedHandCount=0,predictionPending=false,speechRecognition=null,speechListening=false,speechFailed=false;
const API="";
function normalize(points){
 const wrist=points[0],p=points.map(v=>[v.x-wrist.x,v.y-wrist.y,v.z-wrist.z]);
 const scale=Math.max(...p.map(v=>Math.hypot(...v)),0.0001);
 return p.flatMap(v=>v.map(n=>n/scale));
}
async function api(path,options={}){const r=await fetch(API+path,{headers:{"Content-Type":"application/json"},...options});const d=await r.json();if(!r.ok)throw new Error(d.error||"Request failed");return d;}
function dualHandFeatures(hands,handedness){
 const left=new Array(63).fill(0),right=new Array(63).fill(0);
 hands.forEach((pts,index)=>{
  const label=handedness?.[index]?.[0]?.categoryName?.toLowerCase()||"";
  const normalized=normalize(pts);
  if(label==="left")left.splice(0,63,...normalized);
  else if(label==="right")right.splice(0,63,...normalized);
  else if(left.every(v=>v===0))left.splice(0,63,...normalized);
  else if(right.every(v=>v===0))right.splice(0,63,...normalized);
 });
 return [...left,...right];
}
async function refresh(){
 try{const d=await api("/api/health");modelTrained=Boolean(d.model?.trained);$("statusDot").style.background="#65e0c0";$("statusText").textContent="Backend connected";$("sampleCount").textContent=d.samples+" samples";$("statSamples").textContent=d.samples;$("statClasses").textContent=d.labels.length;
 $("classList").innerHTML=d.labels.length?d.labels.map(x=>`<span class="class-chip">${escapeHtml(x.label)} · ${x.n}</span>`).join(""):'<p class="muted">No gesture classes collected yet.</p>';
 }catch(e){modelTrained=null;$("statusText").textContent="Backend offline";$("statusDot").style.background="#ef7777";}
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function setOutputLanguage(value){
 language=value;
 document.querySelectorAll(".lang").forEach(button=>button.classList.toggle("active",button.dataset.lang===value));
}
function appendText(text){
 const sentence=$("sentence"),current=sentence.value.trimEnd();
 sentence.value=current?`${current} ${text}`:text;
 sentence.scrollTop=sentence.scrollHeight;
}
function setupSpeechInput(){
 const Recognition=window.SpeechRecognition||window.webkitSpeechRecognition;
 const button=$("speechInputBtn"),status=$("speechInputStatus"),select=$("speechLanguage");
 if(!button||!status||!select)return;
 if(!Recognition){
  button.disabled=true;
  status.textContent="Speech input is not supported in this browser. Try a current version of Chrome or Edge.";
  return;
 }
 speechRecognition=new Recognition();
 speechRecognition.continuous=true;
 speechRecognition.interimResults=false;
 speechRecognition.maxAlternatives=1;
 speechRecognition.onstart=()=>{
  speechListening=true;speechFailed=false;button.textContent="Stop listening";select.disabled=true;
  status.textContent=`Listening in ${select.options[select.selectedIndex].text}. Speak clearly; click Stop listening when finished.`;
 };
 speechRecognition.onresult=event=>{
  const transcripts=[];
  for(let index=event.resultIndex;index<event.results.length;index++){
   const result=event.results[index];
   if(result.isFinal&&result[0]?.transcript)transcripts.push(result[0].transcript.trim());
  }
  const text=transcripts.filter(Boolean).join(" ");
  if(text){
   appendText(text);
   setOutputLanguage(select.value==="hi-IN"?"hi":"en");
   status.textContent=`Added: ${text}`;
  }
 };
 speechRecognition.onerror=event=>{
  speechFailed=true;
  const messages={
   "not-allowed":"Microphone permission denied. Allow microphone access in browser site settings.",
   "service-not-allowed":"Speech recognition service is unavailable for this site.",
   "no-speech":"No speech detected. Check the microphone and try again.",
   "audio-capture":"No microphone found. Connect a microphone and try again.",
   "network":"Speech recognition needs a working internet connection."
  };
  status.textContent=messages[event.error]||`Speech recognition error: ${event.error||"unknown error"}.`;
 };
 speechRecognition.onend=()=>{
  speechListening=false;button.textContent="Start listening";select.disabled=false;
  if(!speechFailed)status.textContent="Listening stopped. Click Start listening to capture more speech.";
 };
 button.onclick=()=>{
  if(speechListening){speechRecognition.stop();return;}
  speechRecognition.lang=select.value;
  setOutputLanguage(select.value==="hi-IN"?"hi":"en");
  status.textContent="Starting speech recognition…";
  try{speechRecognition.start();}
  catch(error){status.textContent=`Could not start speech recognition: ${error.message||"try again"}.`;}
 };
}
function buildAlphabetVocabulary(){
 const container=$("alphabetVocab");
 if(!container)return;
 container.innerHTML="";
 "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("").forEach(letter=>{
  const button=document.createElement("button");
  button.type="button";
  button.className="starter-word alphabet-letter";
  button.dataset.label=letter;
  button.dataset.hindi=letter;
  button.textContent=letter;
  button.addEventListener("click",()=>{
   $("englishLabel").value=letter;
   $("hindiLabel").value=letter;
   document.querySelectorAll(".alphabet-letter").forEach(item=>item.classList.toggle("active-letter",item===button));
   $("captureHelp").textContent=`Selected letter ${letter}. Make the ${letter} alphabet sign, hold it steady, then capture 40 examples.`;
  });
  container.appendChild(button);
 });
}
async function start(){
 try{
  if(running||stream){
   stop();
  }
  $("startBtn").disabled=true;
  $("stopBtn").disabled=false;
  $("cameraBadge").textContent="CAMERA STARTING";
  $("cameraHelp").textContent="Requesting camera access...";
  if(!window.isSecureContext){
   throw new Error("This page is not secure. Open http://127.0.0.1:5000, not an IP address or http://0.0.0.0.");
  }
  if(!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia){
   throw new Error("Camera API unavailable. Open this page in Chrome or Edge.");
  }

 $("statusText").textContent="Loading AI vision…";
  const constraints=[
   {video:{facingMode:"user",width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}},audio:false},
   {video:{width:{ideal:640},height:{ideal:480},frameRate:{ideal:30,max:30}},audio:false},
   {video:{facingMode:"user"},audio:false},
   {video:true,audio:false}
  ];
  let cameraError=null;
  for(const constraint of constraints){
   try{
    stream=await navigator.mediaDevices.getUserMedia(constraint);
    cameraError=null;
    break;
   }catch(error){
    cameraError=error;
    if(error.name==="NotAllowedError"||error.name==="SecurityError")break;
   }
  }
  if(!stream)throw cameraError||new Error("A camera could not be found.");

  video.srcObject=stream;
  stream.getVideoTracks().forEach(track=>{
   track.addEventListener("ended",()=>{
    if(running){
     stop();
     $("cameraHelp").textContent="The camera stopped unexpectedly. Click Start camera to reconnect.";
    }
   });
  });
  await new Promise((resolve,reject)=>{
   let settled=false;
   const timeout=setTimeout(()=>{
    if(!settled){
     settled=true;
     reject(new Error("The camera did not provide a video image. Close other camera apps and try again."));
    }
   },10000);
   if(video.readyState>=1){
    clearTimeout(timeout);
    settled=true;
    resolve();
    return;
   }
   video.onloadedmetadata=()=>{
    if(settled)return;
    settled=true;clearTimeout(timeout);resolve();
   };
   video.onerror=()=>{
    if(settled)return;
    settled=true;clearTimeout(timeout);reject(new Error("The selected camera could not provide a video stream."));
   };
  });
  try{
   await video.play();
  }catch(playError){
   throw new Error("The browser blocked camera playback. Click Start camera again and allow camera access.");
  }
  await new Promise(resolve=>{
   if(video.readyState>=2 && video.videoWidth>0 && video.videoHeight>0){
    resolve();
    return;
   }
   const timeout=setTimeout(resolve,10000);
   video.oncanplay=()=>{clearTimeout(timeout);resolve();};
  });
  if(video.readyState<2||video.videoWidth===0||video.videoHeight===0){
   throw new Error("The camera opened but no video frame was received. Close other camera apps and try again.");
  }

  const vision=await FilesetResolver.forVisionTasks("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm");
  const landmarkerOptions={
   baseOptions:{
    modelAssetPath:"https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    delegate:"GPU"
   },
   runningMode:"VIDEO",
   numHands:2,
   minHandDetectionConfidence:0.35,
   minHandPresenceConfidence:0.35,
   minTrackingConfidence:0.45
  };
  try{
   landmarker=await HandLandmarker.createFromOptions(vision,landmarkerOptions);
  }catch(gpuError){
   $("captureHelp").textContent="GPU unavailable. Retrying hand tracking with CPU...";
   landmarkerOptions.baseOptions.delegate="CPU";
   landmarker=await HandLandmarker.createFromOptions(vision,landmarkerOptions);
  }

   canvas.width=video.videoWidth;canvas.height=video.videoHeight;drawing=new DrawingUtils(ctx);lastVideoTime=-1;hadTrackedHands=false;trackingEpoch++;
   running=true;$("cameraEmpty").style.display="none";$("cameraBadge").textContent="CAMERA LIVE";$("startBtn").disabled=true;$("stopBtn").disabled=false;$("captureBtn").disabled=false;$("captureHelp").textContent="Hand tracker ready. Use bright, even light and keep the full hand visible.";document.querySelector(".camera-panel").classList.add("camera-on");loop();
 }catch(e){
  if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;}
  if(landmarker){try{landmarker.close();}catch(_error){}landmarker=null;}
  let message=e.message||"Camera could not start.";
  if(e.name==="NotAllowedError"||e.name==="PermissionDeniedError"){
   message="Camera permission denied. Allow Camera access in the Chrome/Edge site settings, then click Start camera again.";
  }else if(e.name==="NotFoundError"||e.name==="DevicesNotFoundError"){
   message="No camera was found. Connect a webcam and check Windows Privacy & security > Camera.";
  }else if(e.name==="NotReadableError"||e.name==="TrackStartError"){
   message="Camera is busy or blocked by another app. Close other camera apps, then try again.";
  }else if(e.name==="OverconstrainedError"){
   message="The camera cannot use the requested settings. Try another camera or browser.";
  }else if(e.name==="AbortError"){
   message="Camera startup was cancelled or blocked. Try again and approve the camera prompt.";
  }
  $("startBtn").disabled=false;
  $("stopBtn").disabled=true;
  $("captureBtn").disabled=true;
  $("statusText").textContent="Camera/model error";$("cameraBadge").textContent="CAMERA ERROR";
  $("cameraHelp").textContent=message;
  $("captureHelp").textContent=message;
 }
}
function stop(){running=false;trackingEpoch++;if(raf)cancelAnimationFrame(raf);if(predictionController)predictionController.abort();predictionController=null;predictionPending=false;if(stream)stream.getTracks().forEach(t=>t.stop());if(landmarker){landmarker.close();landmarker=null;}stream=null;drawing=null;video.srcObject=null;ctx.clearRect(0,0,canvas.width,canvas.height);$("cameraEmpty").style.display="grid";$("cameraBadge").textContent="CAMERA OFF";$("startBtn").disabled=false;$("stopBtn").disabled=true;$("captureBtn").disabled=true;document.querySelector(".camera-panel").classList.remove("camera-on");}
function requestPrediction(features,epoch){
 const controller=new AbortController();
 predictionController=controller;
 predictionPending=true;
 lastSent=Date.now();
 api("/api/predict",{method:"POST",body:JSON.stringify({features}),signal:controller.signal})
  .then(d=>{
   if(!running||epoch!==trackingEpoch)return;
   if(d.accepted){
    $("prediction").textContent=language==="hi"?d.hindi:d.label;
    $("confidence").textContent=`${d.confidence}% model confidence`;
    if(d.label===lastLabel)stable++;else{lastLabel=d.label;stable=1;}
    if(stable>=REQUIRED_STABLE_PREDICTIONS&&Date.now()-lastAppend>850){appendWord(d);lastAppend=Date.now();stable=0;}
   }else{
    lastLabel="";stable=0;$("prediction").textContent="…";
    $("confidence").textContent="Low confidence — hold the sign steady";
   }
  })
  .catch(e=>{if(running&&e.name!=="AbortError")$("confidence").textContent=e.message.includes("not trained")?"Train a model to start recognition":e.message;})
  .finally(()=>{if(predictionController===controller){predictionController=null;predictionPending=false;}});
}
function loop(){
 if(!running)return;
 if(video.readyState>=2&&video.currentTime!==lastVideoTime){
  try{
   lastVideoTime=video.currentTime;
   const result=landmarker.detectForVideo(video,performance.now());
   ctx.clearRect(0,0,canvas.width,canvas.height);
   const hands=result.landmarks||[];
   detectedHandCount=hands.length;
   if(hands.length){
   if(!hadTrackedHands){trackingEpoch++;hadTrackedHands=true;}
    hands.forEach(pts=>{
     drawing.drawConnectors(pts,HandLandmarker.HAND_CONNECTIONS,{color:"#89a8ff",lineWidth:3});
     drawing.drawLandmarks(pts,{color:"#65e0c0",lineWidth:1,radius:3});
    });
    const features=dualHandFeatures(hands,result.handedness);
    $("fingerCount").textContent=`${hands.length} ${hands.length===1?"hand":"hands"} tracked · 21 landmarks per hand`;
    if(modelTrained!==true){
     $("prediction").textContent="—";
     $("confidence").textContent=modelTrained===false?"Capture A-Z or custom poses, then train":"Checking backend connection";
    }
    if(capturing && Date.now()-lastCaptureAt>=100){
     lastCaptureAt=Date.now();
     samples.push(features);
     $("captureCount").textContent=`${samples.length} / 40 samples`;
     $("progressBar").style.width=(samples.length/40*100)+"%";
     if(samples.length>=40)saveSamples();
    }
    else if(modelTrained===true&&!predictionPending&&Date.now()-lastSent>PREDICTION_INTERVAL_MS){
     requestPrediction(features,trackingEpoch);
    }
   }else{if(hadTrackedHands)trackingEpoch++;hadTrackedHands=false;$("prediction").textContent="—";$("confidence").textContent="Use bright light and keep your full hand inside the frame";$("fingerCount").textContent="No hand detected — move closer to the camera";lastLabel="";stable=0;}
  }catch(error){
   $("cameraHelp").textContent="Hand tracking stopped: "+(error.message||"MediaPipe detection error");
   $("confidence").textContent="Hand tracking error";
  }
 }
 raf=requestAnimationFrame(loop);
}
function appendWord(d){const word=language==="hi"?d.hindi:d.label;const el=$("sentence");el.value=el.value.trim()?el.value.trim()+" "+word:word;}
async function saveSamples(){
 capturing=false;$("captureBtn").disabled=false;$("captureBtn").textContent="Capture 40 samples";
 try{const d=await api("/api/samples",{method:"POST",body:JSON.stringify({label:$("englishLabel").value.trim(),hindi_label:$("hindiLabel").value.trim(),samples})});$("captureHelp").textContent=`Saved ${d.saved} samples for ${d.label}. Capture more classes, then train.`;samples=[];$("captureCount").textContent="0 / 40 samples";$("progressBar").style.width="0%";await refresh();}
 catch(e){$("captureHelp").textContent=e.message;samples=[];}
}
$("startBtn").onclick=start;$("stopBtn").onclick=stop;
$("captureBtn").onclick=()=>{
 if(!$("englishLabel").value.trim()||!$("hindiLabel").value.trim()){$("captureHelp").textContent="Enter both English label and Hindi meaning.";return;}
 if(detectedHandCount<1){$("captureHelp").textContent="No hand detected yet. Move one hand inside the frame and hold it 30–60 cm from the camera, then try again.";return;}
 samples=[];lastCaptureAt=0;capturing=true;$("captureBtn").disabled=true;$("captureBtn").textContent="Capturing…";$("captureHelp").textContent="Hand detected. Hold the gesture steadily; 40 spaced frames will be collected.";
};
document.querySelectorAll(".starter-word").forEach(button=>button.onclick=()=>{
 $("englishLabel").value=button.dataset.label;
 $("hindiLabel").value=button.dataset.hindi;
 $("captureHelp").textContent=`Selected ${button.dataset.label}. Capture 40 examples of the sign you want this word to mean.`;
});
$("trainBtn").onclick=async()=>{const b=$("trainBtn");b.disabled=true;b.textContent="Training model…";try{const d=await api("/api/train",{method:"POST",body:"{}"});$("modelResult").textContent=`Model trained · ${d.accuracy}% holdout accuracy · ${d.samples} samples · Classes: ${d.classes.join(", ")}. ${d.note}`;$("statAccuracy").textContent=d.accuracy+"%";await refresh();}catch(e){$("modelResult").textContent=e.message;}finally{b.disabled=false;b.textContent="Train AI model";}};
$("resetBtn").onclick=async()=>{
 if(!window.confirm("Delete every collected gesture and the trained model?"))return;
 const b=$("resetBtn");b.disabled=true;b.textContent="Resetting…";
 try{const d=await api("/api/samples",{method:"DELETE"});$("modelResult").textContent=`Data reset · ${d.deleted} samples deleted`;$("statAccuracy").textContent="—";await refresh();}
 catch(e){$("modelResult").textContent=e.message;}
 finally{b.disabled=false;b.textContent="Reset all collected data";}
};
document.querySelectorAll(".lang").forEach(b=>b.onclick=()=>setOutputLanguage(b.dataset.lang));
$("speakBtn").onclick=()=>{const t=$("sentence").value.trim();if(!t)return;speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(t);u.lang=language==="hi"?"hi-IN":"en-IN";speechSynthesis.speak(u);};
$("undoBtn").onclick=()=>{$("sentence").value=$("sentence").value.trim().split(/\s+/).slice(0,-1).join(" ");};
$("clearBtn").onclick=()=>{$("sentence").value="";};
window.addEventListener("beforeunload",()=>{stop();if(speechListening)speechRecognition.stop();});buildAlphabetVocabulary();setupSpeechInput();refresh();setInterval(refresh,10000);
