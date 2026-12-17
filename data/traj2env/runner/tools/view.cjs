const {chromium}=require('/usr/local/lib/node_modules/openclaw/node_modules/playwright-core');
const path=require('node:path');
const assert=require('node:assert/strict');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/opt/pw-browsers/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell',env:{HOME:'/tmp',PATH:'/usr/bin:/bin'}});
 try{
 const page=await browser.newPage(); const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push('unexpected request')});
 for(const w of [1440,390]){
  await page.setViewportSize({width:w,height:950});
  await page.goto('file://'+path.resolve('private/publication/atlas.html'));
  await page.waitForTimeout(250);
  assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),true);
  console.log(w,(await page.locator('main').innerText()).slice(0,700));
  await page.screenshot({path:'private/dashboard-'+w+'.png',fullPage:true});
 }
 assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
