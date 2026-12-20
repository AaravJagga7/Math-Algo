// Run after npm run build, with the API listening on localhost:8765.
import { spawn } from 'node:child_process'
import { mkdtempSync, rmSync, mkdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as pause } from 'node:timers/promises'
import assert from 'node:assert/strict'
import { preview } from 'vite'

const apiPort=Number(process.env.CURVANCE_TEST_PORT||8765)
const server = await preview({preview:{host:'127.0.0.1',port:0,strictPort:false,
  proxy:{'/api':'http://127.0.0.1:'+apiPort}}})
const url = 'http://127.0.0.1:'+server.httpServer.address().port
const mode=process.env.CURVANCE_FIXTURE
const profile = mkdtempSync(join(tmpdir(),'curvance-smoke-'))
const browser = spawn(process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe', [
  '--headless','--no-first-run','--disable-background-networking','--disable-sync',
  '--user-data-dir='+profile,'--remote-debugging-port=0','about:blank'
],{windowsHide:true})
try {
  const health = await (await fetch(url+'/api/health')).json()
  assert.equal(health.rows,768)
  const endpoint = await new Promise((resolve,reject)=>{
    const timer = setTimeout(()=>reject(Error('Browser timeout')),10000)
    browser.on('error', reject)
    browser.stderr.on('data',buf=>{
      const match = String(buf).match(/ws:\/\/127.0.0.1:(\d+)/)
      if(match){clearTimeout(timer);resolve('http://127.0.0.1:'+match[1])}
    })
  })
  const targets = await (await fetch(endpoint+'/json')).json()
  const ws = new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl)
  await new Promise(resolve=>ws.onopen=resolve)
  let id=0
  function call(method,params) {
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>reject(Error(method+' timed out')),6000)
      ws.onmessage=e=>{
        const r=JSON.parse(e.data)
        if(r.id===id){clearTimeout(timer);resolve(r.result)}
      }
      ws.send(JSON.stringify({method,params,id:++id}))
    })
  }
  async function evaluate(expression) {
    const r=await call('Runtime.evaluate',{expression,returnByValue:true})
    return r.result.value
  }
  if(mode==='loaded'){
    await call('Page.addScriptToEvaluateOnNewDocument',{source:`
      const request=window.fetch.bind(window)
      const gate=new Promise(resolve=>window.releaseHealth=resolve)
      window.fetch=(path,...args)=>path==='/api/health'
        ?gate.then(()=>request(path,...args)):request(path,...args)
    `})
  }
  await call('Page.navigate',{url})
  if(mode==='loaded'){
    const loading="document.querySelector('main[role=status]')?.textContent.includes('Loading')"
    for(let i=0;i<80 && !await evaluate(loading);i++) await pause(100)
    assert.ok(await evaluate(loading))
    await evaluate('window.releaseHealth()')
  }
  async function until(expression){
    for(let i=0;i<70;i++){
      if(await evaluate(expression))return
      await pause(90)
    }
    throw Error(expression+' failed on '+await evaluate("document.body.innerText.slice(0,420)"))
  }
  const visible=text=>until('document.body.innerText.toLowerCase().includes('+JSON.stringify(text.toLowerCase())+')')
  async function click(selector,index=0){
    await until('!!document.querySelectorAll('+JSON.stringify(selector)+')['+index+']')
    await evaluate('document.querySelectorAll('+JSON.stringify(selector)+')['+index+'].click()')
    await pause(140)
  }
  async function select(selector,value){
    await evaluate(`(()=>{const s=document.querySelector('${selector}');s.value='${value}';s.dispatchEvent(new Event('change',{bubbles:true}))})()`)
    await pause(160)
  }
  const fits=()=>until("document.documentElement.scrollWidth<=innerWidth")
  const pages=['overview','prediction','dataset','optimization','model-evaluation']
  async function capture(page,width){
    if(!process.env.CURVANCE_SCREENSHOTS||mode!=='loaded')return
    await evaluate("window.scrollTo({top:0,behavior:'instant'})")
    await pause(200)
    const dir=join(process.cwd(),'..','screenshots')
    mkdirSync(dir,{recursive:true})
    const height=await evaluate('document.documentElement.scrollHeight')
    const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true,clip:{x:0,y:0,width,height,scale:1}})
    writeFileSync(join(dir,page+'-'+width+'.png'),Buffer.from(shot.data,'base64'))
  }
  await until("!!document.querySelector('.stage canvas')")
  if(mode==='loaded' && process.env.CURVANCE_SCREENSHOTS) {
    await evaluate(`document.body.insertAdjacentHTML('afterbegin','<div style="color:#ddd;text-align:center;font-size:13px;padding:4px;background:#242424">Interface preview · synthetic test data · no assessed results</div>')`)
  }
  assert.equal(await evaluate("document.querySelectorAll('nav a').length"),5)
  for(const width of [1280,390]){
    await call('Emulation.setDeviceMetricsOverride',{width,height:850,deviceScaleFactor:1,mobile:width<500})
    for(const [i,page] of pages.entries()){
      await click('nav a',i)
      await until(`document.querySelector('nav a[aria-current]')?.hash==='#${page}'`)
      await fits()
      assert.ok(!await evaluate("/E(0[1-9]|1[0-2])\\b|M[0-5]\\b|python -m|SHA-256|AI255TBC/.test(document.body.innerText)"))
      if(i===0){
        await until("!!document.querySelector('.stage canvas')")
        await click('.race-bar .primary')
        if(mode==='missing'||mode==='stale')await visible(mode==='missing'?'Results unavailable':'Results out of date')
        if(mode==='loaded'){
          await visible('Final iterate diagnostics')
          await pause(1500)
          await capture(page,width)
        }
      }
      if(i===1){
        assert.equal(await evaluate("document.querySelectorAll('input[type=number]').length"),8)
        assert.equal(await evaluate("document.querySelectorAll('input[type=checkbox]').length"),0)
        assert.deepEqual(await evaluate("[...document.querySelectorAll('.measurement small')].map(n=>n.textContent)"),
          ['count','mg/dL','mmHg','mm','µU/mL','kg/m²','dimensionless','years'])
        assert.deepEqual(await evaluate("[...document.querySelectorAll('input[type=number]')].map(n=>n.value)"),['2','120','72','23','80','28.5','0.450','33'])
        assert.ok(!await evaluate("!!document.querySelector('.actual')"))
        if(mode==='missing'||mode==='stale'){
          assert.ok(await evaluate("document.querySelector('form button').disabled"))
          await visible(mode==='missing'?'Model unavailable':'Model out of date')
        }
      }
      if(mode!=='loaded')continue
      if(i===1){
        await click('form .primary')
        await until("!!document.querySelector('.actual') && !!document.querySelector('.estimate')")
        await visible('Additive logit contributions')
        await capture(page,width)
        await evaluate(`(()=>{const n=document.querySelector('#insulin'); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n,''); n.dispatchEvent(new Event('input',{bubbles:true}))})()`)
        await visible('Blank optional measurements use fitted imputation')
        await click('form .primary')
        await visible('2-hour serum insulin · median')
        await evaluate("document.querySelector('.flower .petal').dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}))")
        await until("document.querySelector('#pregnancies').value==='3' && !!document.querySelector('.actual')")
        const {x,y}=await evaluate(`(()=>{
          const target=document.querySelector('.flower .petal circle')
          target.scrollIntoView({block:'center',behavior:'instant'})
          const rect=target.getBoundingClientRect()
          return {x:rect.left+rect.width/2,y:rect.top+rect.height/2}
        })()`)
        await call('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',buttons:1,clickCount:1})
        await call('Input.dispatchMouseEvent',{type:'mouseMoved',x:x+35,y,button:'left',buttons:1})
        await call('Input.dispatchMouseEvent',{type:'mouseReleased',x:x+35,y,button:'left',buttons:0})
        await until("Number(document.querySelector('#pregnancies').value)>3 && !!document.querySelector('.actual')")
        await click('form button[type=button]')
        assert.ok(await evaluate("document.querySelector('#insulin').value==='80' && !document.querySelector('.actual')"))
        await evaluate(`(()=>{const n=document.querySelector('#age'); Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n,'-1'); n.dispatchEvent(new Event('input',{bubbles:true}))})()`)
        await click('form .primary')
        await until("!!document.querySelector('[role=alert]')")
      }
      if(i===2){
        await until("!!document.querySelector('figure svg') && !!document.querySelector('.matrix')")
        await capture(page,width)
        await select('main select','full')
        await click('.tabs button',1)
        await until("document.querySelectorAll('.comparison tbody tr').length===35")
        await visible('Median κ₂(H)')
      }
      if(i===3){
        await visible('Final iterate diagnostics')
        await capture(page,width)
        await click('.playback button')
        await visible('Pause')
        await select('main select','E02')
        await visible('IRLS')
        await select('main select','E08')
        await visible('Damped Newton')
        await click('.tabs button',1)
        await until("document.querySelectorAll('.matrix').length===2")
        await click('.tabs button',2)
        for(const key of ['E03','E04']){
          await select('.picker select',key)
          await until("!!document.querySelector('polyline[stroke-dasharray]') && document.body.innerText.includes('R²')")
          await fits()
        }
        await click('.tabs button',3)
        for(const key of ['E05','E06','E07','E10']){
          await select('.picker select',key)
          await until("!!document.querySelector('main figure')")
          if(key==='E06')await visible('Singular Hessian')
          await fits()
        }
      }
      if(i===4){
        await until("!!document.querySelector('.confusion') && document.querySelectorAll('figure svg').length>=2")
        await capture(page,width)
        await click('.tabs button',1)
        await visible('Development comparison')
        await click('.tabs button',2)
        await visible('Calibration bin counts')
        await click('.tabs button',3)
        await visible('Regularization coefficient paths')
        await select('.picker select','E11')
        await visible('Compare a fitted term')
        await select('main label:not(.picker) select','insulin')
        await visible('Excluded')
        assert.ok(!await evaluate("document.body.innerText.includes('Regularization coefficient paths')"))
      }
      await fits()
    }
    console.log(mode||'live','five sections at width',width)
  }
  await call('Page.navigate',{url:url+'/?lesson'})
  await pause(1400)
  assert.ok(await evaluate("!!document.querySelector('#predict')"))
  console.log('Lesson loaded')
  ws.close()
} finally {
  browser.kill()
  await server.close()
  await pause(600)
  rmSync(profile,{recursive:true,force:true,maxRetries:5})
}
