/* Test the downloaded, self-contained report, with network access blocked. */
const {chromium}=require('/usr/local/lib/node_modules/openclaw/node_modules/playwright-core');
const path=require('node:path');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:'/opt/pw-browsers/chromium_headless_shell-1234/chrome-headless-shell-linux64/chrome-headless-shell',env:{HOME:'/tmp',PATH:'/usr/bin:/bin'}});
 const errors=[];
 try{
  for(const width of [1440,1024,768,390,320]){
   const page=await browser.newPage({viewport:{width,height:960},acceptDownloads:true});
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',r=>{if(!r.url().startsWith('file://')) errors.push('unexpected request')});
   await page.goto('file://'+path.resolve('private/publication/atlas.html'));
   const data=JSON.parse(await page.locator('#snapshot').textContent());
   const fits=async()=>assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth),'Overflow on '+width);
   await fits();
   await page.locator('[data-stage=generation]').click();
   assert.equal(await page.locator('#origin').isVisible(),false);
   await page.locator('[data-stage=evaluation]').click();
   await page.locator('#origin').selectOption('producer/pi-qwen');
   await fits();
   await page.locator('#matrix .tile:visible').first().click();
   assert.match(await page.locator('#context').innerText(),/Source.*Qwen/);
   assert.match(await page.locator('#range').innerText(),/of 7$/);
   const reference=data.environments.filter(e=>e.provenance==='reference_continuation' && e.status==='done')[0];
   if(reference){
    await page.locator('#origin').selectOption('reference_continuation');
    await fits();
    await page.locator('#matrix .tile:visible').first().click();
    assert.match(await page.locator('#context').innerText(),/Reference/);
    await page.locator('[data-tab=environments]').click();
    await page.locator('#query').fill(reference.id);
    await page.locator('#registry [data-idx]').first().click();
    assert.match(await page.locator('#dialog-content').innerText(),/zero score/);
    assert.equal(await page.locator('a[href*="continuations/"]').count(),1);
    await page.locator('#eval-jump').click();
    assert.match(await page.locator('#range').innerText(),/of 6$/);
    const download=page.waitForEvent('download');
    await page.locator('#export').click();
    const body=await fs.readFile(await(await download).path(),'utf8');
    assert.equal(body.trim().split(/\r?\n/).length,7);
    assert.ok(body.includes('reference_continuation'));
   }
   await page.locator('#clear').click();
   if(data.evaluation.some(r=>r.interruption_url)){
    await page.locator('[data-tab=evaluation]').click();
    await page.locator('#query').fill('interrupted');
    await page.locator('#registry [data-idx]').first().click();
    assert.equal(await page.locator('a[href*="interruptions/"]').count(),1);
    assert.match(await page.locator('#dialog-content').innerText(),/earlier attempt/);
    await page.keyboard.press('Escape');
    await page.locator('#clear').click();
   }
   await page.locator('#weights').click();
   assert.match(await page.locator('#detail-title').innerText(),/matrix/);
   await page.keyboard.press('Escape');
   await fits();
   console.log('UI checks passed at',width,'px');
   await page.close();
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
