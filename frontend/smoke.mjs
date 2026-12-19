// Run after npm run build, with the API listening on localhost:8765.
import { spawn } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { setTimeout as pause } from 'node:timers/promises'
import assert from 'node:assert/strict'
import { preview } from 'vite'

const server = await preview({preview:{host:'127.0.0.1',port:5180,strictPort:true}})
const url = 'http://127.0.0.1:5180'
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
  await call('Page.navigate',{url})
  for(let i=0;i<80 && !await evaluate("document.body?.innerText.includes('Source fingerprint')");i++) await pause(100)
  assert.ok(await evaluate("document.body.innerText.includes('Source fingerprint')"))
  for(const width of [1280,390]){
    await call('Emulation.setDeviceMetricsOverride',{width,height:850,deviceScaleFactor:1,mobile:width<500})
    for(let i=0;i<8;i++){
      await evaluate('document.querySelectorAll("nav button")['+i+'].click()')
      await pause(120)
      assert.ok(await evaluate('document.querySelector("nav button[aria-current]").innerText.includes(document.querySelector("h1").innerText)'))
      assert.ok(await evaluate('document.documentElement.scrollWidth<=innerWidth && !!document.querySelector("section").innerText'))
      if(process.env.CURVANCE_FIXTURE){
        if(i===1) assert.ok(await evaluate("!!document.querySelector('figure svg') && !!document.querySelector('.matrix')"))
        if(i===2){
          await evaluate(`(()=>{
            const f=document.querySelector('form')
            f.elements.pregnancies.value='0'
            f.elements.age.value='38'
            f.elements.pedigree.value='0.5'
            f.requestSubmit()
          })()`)
          await pause(300)
          assert.ok(await evaluate("document.body.innerText.includes('Additive logit terms')"))
          assert.ok(await evaluate("!!document.querySelector('.estimate') && document.querySelectorAll('.bar').length>=3"))
        }
        if(i===3 || i===4) assert.ok(await evaluate("!!document.querySelector('.matrix')"))
        if(i===5) assert.ok(await evaluate("document.querySelectorAll('details').length>=42"))
        if(i===6){
          for(let id=1;id<=12;id++){
            await evaluate(`(()=>{
              const select=document.querySelector('section select')
              select.selectedIndex=${id-1}
              select.dispatchEvent(new Event('change',{bubbles:true}))
            })()`)
            await pause(80)
            for(let attempt=0;attempt<40 && !await evaluate("!!document.querySelector('section figure')");attempt++) await pause(100)
            assert.ok(await evaluate("!!document.querySelector('section figure') && document.documentElement.scrollWidth<=innerWidth"),'research '+id)
          }
        }
        if(i===7){
          await evaluate("document.querySelector('details summary').click()")
          for(let attempt=0;attempt<40 && !await evaluate("!!document.querySelector('details pre')");attempt++) await pause(100)
          assert.ok(await evaluate("document.querySelector('details pre')?.innerText.includes('objective')"))
          assert.ok(await evaluate('document.documentElement.scrollWidth<=innerWidth'))
        }
      }
    }
    console.log('Eight pages at width',width)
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

