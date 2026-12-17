const {spawn}=require('node:child_process'),fs=require('fs'),path=require('path'),{pathToFileURL}=require('url'),os=require('os'),c=require('crypto');
const dir=path.resolve(process.argv[2]),url=pathToFileURL(path.join(dir,'watch.html')).href;
const vdir=fs.mkdtempSync(path.join(__dirname,'verification','player-'));
fs.copyFileSync(__filename,path.join(vdir,'check_player.cjs'));
console.log(vdir);
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'robot-clip-preview-'));
const proc=spawn('<SYSTEM>/Program Files/Google/Chrome/Application/chrome.exe',['--headless','--disable-gpu','--no-first-run','--no-default-browser-check','--disable-background-networking','--disable-extensions','--disable-sync','--user-data-dir='+profile,'--remote-debugging-pipe','about:blank'],{stdio:['ignore','ignore','pipe','pipe','pipe'],windowsHide:true});
let tail='',pending={},ix=0,logs='';
proc.stderr.on('data',d=>{logs=(logs+d).slice(-1300)});
proc.stdio[4].on('data',d=>{const parts=(tail+d.toString()).split('\0');tail=parts.pop();for(const v of parts){if(!v) continue;const msg=JSON.parse(v);if(pending[msg.id])pending[msg.id](msg)}});
function call(method,params={},sessionId){return new Promise((res,rej)=>{const id=++ix,t=setTimeout(()=>rej(Error(method+' timeout '+logs)),9000);
pending[id]=m=>{clearTimeout(t);if(m.error)rej(Error(m.error.message));else res(m.result)};
proc.stdio[3].write(JSON.stringify({method,id,params,sessionId})+'\0')})}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
(async()=>{
const {targetId}=await call('Target.createTarget',{url:'about:blank'});
const {sessionId:id}=await call('Target.attachToTarget',{targetId,flatten:true});
await call('Emulation.setDeviceMetricsOverride',{width:1460,height:920,deviceScaleFactor:1,mobile:false},id);
await call('Page.navigate',{url},id);
const run=async expression=>{const m=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true},id);if(m.exceptionDetails)throw Error(m.exceptionDetails.exception?.description||m.exceptionDetails.text);return m.result.value};
for(let j=0;j<35;j++){await sleep(140);if(await run('document.querySelector("video")?.readyState>=2'))break}
let result=await run('({ready:v.readyState, duration:v.duration, count:scenes.length, error:v.error?.message || "", width:document.documentElement.scrollWidth, title:document.title})');
console.log(result);
if(!result.ready||result.duration!==98||result.count!==7)throw Error(JSON.stringify(result));
await run("$('list').children[4].click()");await sleep(350);
await run("v.pause();$('events').children[2].click()");await sleep(450);
const shot=async name=>{const s=await call('Page.captureScreenshot',{format:'jpeg',quality:85},id);fs.writeFileSync(path.join(vdir,name+'.jpg'),Buffer.from(s.data,'base64'))};
result.jumped=await run("[current,+range.value,v.currentTime,v.paused]");console.log(result.jumped);
await shot('overview');
await run("$('next').click();$('zoom').value=2;focus()");await sleep(350);
result.single=await run("[current,+range.value,v.style.transform]");console.log(result.single);
await shot('single');
await run("$('back').click();$('speed').value=2;$('speed').onchange();$('loop').click()");await sleep(350);
result.back=await run("[+range.value,v.playbackRate,repeat]");console.log(result.back);
if(result.jumped[0]!=4||result.jumped[1]!=306||result.single[1]!=307||result.back[0]!=306||result.back[1]!=2||!result.back[2])throw Error('player condition mismatch');
result.source=c.createHash('sha256').update(fs.readFileSync(path.join(dir,'watch.html'))).digest('hex');
fs.writeFileSync(path.join(vdir,'verified.json'),JSON.stringify(result,null,2))
})().catch(e=>{console.log(String(e));fs.writeFileSync(path.join(vdir,'failed.json'),JSON.stringify({error:String(e),logs}));process.exitCode=1}).finally(()=>{if(proc.exitCode===null)call('Browser.close').catch(()=>proc.kill())});
