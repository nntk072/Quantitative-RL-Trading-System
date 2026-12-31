/* Exercise the Studio workspace, notebook, editor and paper workflow in a browser. */
const {chromium}=require(process.env.PLAYWRIGHT_MODULE);
const fs=require('node:fs');
const assert=require('node:assert/strict');
const {selectChartSymbol}=require('./chart-navigation.cjs');
const {checkDrawingControl}=require('./visual-snapshot.cjs');
const {STUDIO_URL:url,STUDIO_OUTPUT:out}=process.env;
const result={errors:[], checks:[], cold_ms:[], warm_ms:[], viewports:[]};
(async()=>{
 const browser=await chromium.launch({headless:true});
 try {
  for(let i=0;i<5;i++){
   const context=await browser.newContext({viewport:{width:1440,height:900},locale:"en-US"});
   const page=await context.newPage();
   await page.route('**/*',r=>new URL(r.request().url()).origin===url?r.continue():r.abort());
   await page.routeWebSocket('**/*',ws=>ws.close());
   const start=Date.now(); await page.goto(url); await page.getByRole('button',{name:'Workspace tools'}).waitFor();
   result.cold_ms.push(Date.now()-start);
   await context.close();
  }
  for(const [width,height,theme,locale] of [[1440,900,"dark","en-US"],[1280,720,"light","de-DE"],[768,900,"dark","vi-VN"],[390,844,"light","en-GB"]]){
   const context=await browser.newContext({viewport:{width,height},locale,colorScheme:theme,reducedMotion:"reduce",...(width===1440?{recordVideo:{dir:out+"/gate4-videos",size:{width:960,height:600}}}:{})});
   const page=await context.newPage();
   const video=page.video();
   page.on('pageerror',e=>result.errors.push(e.message));
   page.on('response',async response=>{
    if(response.status()>=400) result.errors.push("HTTP "+response.status()+" "+new URL(response.url()).pathname+" "+(await response.text().catch(()=>"")).slice(0,300));
   });
   page.on('console',message=>{if(message.type()==="error") result.errors.push(message.text());});
   page.on('dialog',async dialog=>{
    if(dialog.type()==="confirm" && (dialog.message().includes("workspace draft") ||
      dialog.message()==="Replace the current editor draft?")) {
     result.checks.push("fixture draft discard confirmation"); await dialog.accept();
    } else {result.errors.push("Unexpected dialog: "+dialog.message()); await dialog.dismiss();}
   });
   await page.route('**/*',r=>new URL(r.request().url()).origin===url?r.continue():r.abort());
   await page.routeWebSocket('**/*',ws=>ws.close());
   await page.goto(url);
   if(theme==="light") {
    await page.evaluate(()=>localStorage.setItem("qrl_studio_theme_v2","light")); await page.reload();
   }
   const tools=page.getByRole('button',{name:'Workspace tools'});
   if (width === 1440 || width === 1280) {
    await checkDrawingControl(page, theme, out);
    result.checks.push('drawing control visual baseline: '+theme);
   }
   await page.screenshot({path:out+"/gate4-before-"+width+".png"});
   await tools.click();
   await page.getByRole('button',{name:'New thread'}).click();
   await page.getByPlaceholder('@run, @chart, @file, @trade, @study').fill('@file example');
   await page.getByRole('button',{name:'Search',exact:true}).click();
   await page.getByRole('button',{name:'Open',exact:true}).first().waitFor();
   await page.getByRole('button',{name:'Open',exact:true}).first().click();
   await page.getByRole('button',{name:'Notebook',exact:true}).click();
   await page.getByLabel('Notebook name').fill('workflow-'+width);
   await page.getByRole('button',{name:'Open notebook'}).click();
   await page.getByText('Opening never runs cells.',{exact:false}).waitFor();
   await page.getByRole('button',{name:'Add Markdown'}).click();
   await page.getByLabel('CSV snapshot').fill('data/bars.csv');
   await page.getByRole('button',{name:'Add query'}).click();
   await page.getByRole('button',{name:'Add chart'}).click();
   const saved = page.waitForResponse(response => {
    try { return response.request().postDataJSON()?.action === "notebook_save"; }
    catch { return false; }
   });
   await page.getByRole('button',{name:'Save cells'}).click();
   const savedResponse = await saved;
   if (!savedResponse.ok()) throw Error("Notebook save failed: "+await savedResponse.text());
   await page.getByRole('button',{name:'Run saved cell'}).nth(1).click();
   await page.getByText('snapshot_view',{exact:false}).first().waitFor();
   await page.getByRole('button',{name:'Editor',exact:true}).click();
   await page.getByLabel('Source search').fill('example.py');
   await page.getByRole('button',{name:'Search files'}).click();
   await page.getByRole('button',{name:'qrl/studio/example.py'}).click();
   await page.getByRole('button',{name:'Copy to draft'}).click();
   await page.getByLabel('Note editor').fill('def example():\n    return 2\n');
   await page.getByRole('button',{name:'Preview diff'}).click();
   await page.getByRole('button',{name:'Apply selected changes'}).click();
   await page.getByRole('button',{name:'Undo owned revision'}).click();
   await page.screenshot({path:out+"/gate4-after-"+width+".png"});
   if(width===1440){
    await page.screenshot({path:out+'/gate4-editor.png'});
    for(let i=0;i<30;i++){
     const start=Date.now(); await page.getByRole('button',{name:'Assistant',exact:true}).click();
     await page.getByRole('button',{name:'Editor',exact:true}).click(); result.warm_ms.push(Date.now()-start);
    }
   }
   await page.keyboard.press('Escape');
   await page.getByLabel('Local workspace tools').waitFor({state:"hidden",timeout:5000});
   await page.evaluate(()=>document.documentElement.style.zoom='200%');
   await tools.click(); await page.locator('#close-workspace-tools').click();
   result.viewports.push({width,height,theme,locale,zoom:"200%",reduced_motion:true});
   if(width===1440){
    await page.evaluate(()=>document.documentElement.style.zoom='100%');
    await page.reload();
    const chartWindow=page.locator('.chart-window').first();
    await chartWindow.locator('.kline-host').waitFor();
    await chartWindow.hover();
    await chartWindow.getByRole('button',{name:'Maximize',exact:true}).click();
    await chartWindow.getByRole('button',{name:'Restore',exact:true}).click();
    await chartWindow.getByRole('button',{name:'Minimize',exact:true}).click();
    await page.getByRole('button',{name:'Open chart',exact:true}).click();
    await page.locator('.chart-window .kline-host canvas').first().waitFor();
    await chartWindow.hover();
    await chartWindow.getByRole('button',{name:'Close',exact:true}).click();
    await page.getByRole('button',{name:'Open chart',exact:true}).click();
    await page.locator('.chart-window .kline-host canvas').first().waitFor();
    result.checks.push('chart maximize, restore, minimize, dock reopen and close');
    await page.getByRole('button',{name:'Switch to $100K demo account',exact:true}).first().click();
    await selectChartSymbol(page,'BTC','BTCUSDT');
    await page.locator('.chart-pane-root[data-paper-active="true"]').waitFor();
    await page.getByLabel('Bar count').selectOption('500');
    await page.locator('.chart-pane-root[data-paper-active="true"]').waitFor();
    result.checks.push('paper account reconnects after changing bar count');
    let releaseRefresh, refreshReceived;
    const held = new Promise(resolve => { releaseRefresh = resolve; });
    const received = new Promise(resolve => { refreshReceived = resolve; });
    await page.route('**/api/chart/refresh', async route => {
      const response = await route.fetch();
      const data = await response.json();
      data.candles[data.candles.length - 1].close = 999999;
      refreshReceived();
      await held;
      await route.fulfill({response, json:data});
    });
    await page.evaluate(() => document.dispatchEvent(new Event('visibilitychange')));
    await received;
    const reload = page.waitForResponse(r => r.url().endsWith('/api/chart/load') && r.ok());
    await page.getByLabel('Bar count').selectOption('250');
    await reload;
    await page.locator('.chart-pane-root[data-paper-active="true"]').waitFor();
    const staleResponse = page.waitForResponse(r => r.url().endsWith('/api/chart/refresh'));
    releaseRefresh();
    await staleResponse;
    await page.waitForTimeout(150);
    assert.ok(!(await page.locator('.floating-buy').innerText()).includes('999999'));
    await page.unroute('**/api/chart/refresh');
    result.checks.push('delayed paper refresh cannot overwrite a reloaded chart');
    await page.getByRole('button',{name:'1D',exact:true}).click();
    await page.locator('button[aria-pressed="true"]').filter({hasText:'1D'}).waitFor();
    await page.getByRole('button',{name:'Indicators',exact:true}).click();
    const picker=page.getByRole('dialog',{name:'Indicators'});
    await picker.getByPlaceholder('Search indicators').fill('RSI');
    await picker.getByRole('button',{name:'Pin RSI'}).click();
    await picker.getByRole('button',{name:/RSI Relative Strength Index/}).click();
    await picker.getByRole('button',{name:/RSI Relative Strength Index/}).click();
    await picker.getByRole('button',{name:'Favorites'}).click();
    await picker.getByRole('button',{name:/RSI Relative Strength Index/}).waitFor();
    await page.keyboard.press('Escape');
    await page.getByRole('button',{name:'Go to date',exact:true}).click();
    await page.getByRole('dialog',{name:'Go to date'}).getByLabel('Year').waitFor();
    await page.keyboard.press('Escape');
    const grip=page.locator('.drawing-grip'); const gb=await grip.boundingBox(); assert.ok(gb);
    await page.mouse.move(gb.x+gb.width/2,gb.y+gb.height/2); await page.mouse.down();
    await page.mouse.move(gb.x+70,gb.y+45,{steps:8}); await page.mouse.up();
    await page.locator('.drawing-rail').getByRole('button',{name:'Favorite drawing tools'}).click();
    await page.getByRole('button',{name:'Pin Long R:R'}).click();
    await page.keyboard.press('Escape');
    await page.locator('.floating-buy:not([disabled])').click();
    const stopUnit=page.getByLabel('Stop Loss · Unit');
    await stopUnit.selectOption('points');
    await page.locator('#ticket-stop').fill('10');
    await page.locator('#ticket-stop').blur();
    const entry=Number(await page.locator('#ticket-entry').inputValue());
    await stopUnit.selectOption('price');
    assert.ok(Math.abs(Number(await page.locator('#ticket-stop').inputValue())-entry+10)<0.02);
    await page.locator('#ticket-stop').fill(String(Number((entry - 10.01).toFixed(2))));
    await page.locator('#ticket-stop').blur();
    await page.getByText('Price must match the instrument tick size', {exact:true}).waitFor();
    assert.ok(await page.locator('#btn-place-order').isDisabled());
    await page.locator('#ticket-stop').fill(String(entry - 10));
    await page.locator('#ticket-stop').blur();
    result.checks.push('off-tick bracket is blocked before submission');
    await stopUnit.selectOption('ticks');
    await page.locator('#ticket-stop').fill('200');
    await page.locator('#ticket-stop').blur();
    await stopUnit.selectOption('price');
    assert.ok(Math.abs(Number(await page.locator('#ticket-stop').inputValue())-entry+10)<0.02);
    await stopUnit.selectOption('usd');
    await page.locator('#ticket-stop').fill('25');
    await page.locator('#ticket-stop').blur();
    await stopUnit.selectOption('price');
    assert.ok(Math.abs(Number(await page.locator('#ticket-stop').inputValue())-entry+25)<0.02);
    await stopUnit.selectOption('usd');
    await page.locator('#ticket-sizing').selectOption('cash_risk');
    await stopUnit.locator('option[value="usd"]:disabled').waitFor({state:'attached'});
    await page.waitForFunction(()=>document.querySelector('[aria-label="Stop Loss · Unit"]')?.value==='price');
    await page.locator('#ticket-qty').fill('30');
    await page.waitForFunction(()=>document.querySelector('#btn-place-order')?.disabled===false);
    await page.locator('#ticket-sizing').selectOption('units');
    await page.locator('#ticket-qty').fill('1');
    const stop=page.locator('.chart-order-draft-line button[aria-label="Stop Loss"]');
    await stop.waitFor(); const sb=await stop.boundingBox(); assert.ok(sb);
    const oldStop=await page.locator('#ticket-stop').inputValue();
    await page.screenshot({path:out+'/chart-execution-draft.png'});
    await page.mouse.move(sb.x+sb.width/2,sb.y+sb.height/2); await page.mouse.down();
    await page.mouse.move(sb.x+sb.width/2,sb.y-15,{steps:6}); await page.mouse.up();
    assert.notEqual(await page.locator('#ticket-stop').inputValue(),oldStop);
    result.checks.push('indicator search and favorites, calendar, drawing toolbar drag, order stop drag');
    await page.locator('#btn-place-order:not([disabled])').click();
    await page.getByText(/Opened LONG/).first().waitFor();
    const opened=await page.evaluate(async()=>await (await fetch('/api/trade/account')).json());
    if(!opened.open_position) throw Error('Paper ticket failed '+JSON.stringify({account:opened, text:await page.locator('body').innerText().then(x=>x.slice(-2500))}));
    await page.locator('#btn-flat-order').click();
    await page.waitForFunction(async()=>!(await (await fetch('/api/trade/account')).json()).open_position);
    const execution=page.locator('.studio-docked-panel').filter({has:page.locator('header strong').getByText('Execution',{exact:true})});
    await execution.getByRole('button',{name:'Panel options'}).click();
    await page.screenshot({path:out+'/panel-options.png'});
    await page.getByRole('menuitem',{name:'Undock order ticket'}).click();
    const floatBox=await execution.boundingBox(); assert.ok(floatBox && floatBox.width<=410 && floatBox.height<=670, 'floating ticket fits its content');
    await page.screenshot({path:out+'/panel-floating.png'});
    await execution.getByRole('button',{name:'Panel options'}).click();
    await page.getByRole('menuitem',{name:'Dock right'}).click();
    const header=execution.locator('header.execution-placement');
    for (const place of ['bottom','top','left','right']) {
      await header.waitFor(); const start=await header.boundingBox(); assert.ok(start);
      const hit=await page.evaluate(({x,y})=>document.elementFromPoint(x,y)?.outerHTML.slice(0,250),{x:start.x+20,y:start.y+start.height/2});
      assert.ok(hit, 'panel header is visible');
      await page.mouse.move(start.x+20,start.y+start.height/2); await page.mouse.down();
      await page.mouse.move(start.x+60,start.y+start.height/2+20,{steps:10});
      const target=page.locator(`[data-placement="${place}"]`); await target.waitFor({timeout:5000}).catch(async e=>{await page.screenshot({path:out+'/drag-failure.png'}); throw e;});
      const end=await target.boundingBox(); assert.ok(end);
      await page.mouse.move(end.x+end.width/2,end.y+end.height/2,{steps:12});
      await page.mouse.move(end.x+end.width/2+1,end.y+end.height/2); await page.mouse.up();
      await page.locator('.dock-drop-layer').waitFor({state:'hidden'});
      await page.waitForFunction(place=>{
        const layout=JSON.parse(sessionStorage.getItem('qrl_studio_flexlayout_v13')||'{}');
        return layout.borders?.some(b=>b.location===place && b.children?.some(c=>c.id==='b-execution'));
      },place);
      await page.waitForFunction(({place})=>{
        const h=[...document.querySelectorAll('header.execution-placement')].find(x=>x.querySelector('strong')?.textContent==='Execution');
        const r=h?.getBoundingClientRect(); if(!r) return false;
        return place==='bottom'?r.y>innerHeight*.45:place==='top'?r.y<300 && r.width>800: r.width<600;
      },{place});
    }
    await execution.getByRole('button',{name:'Panel options'}).click();
    await page.getByRole('menuitem',{name:'Dock right'}).click();
    result.checks.push('panel menu, undock and drag docking');
    const live=page.locator('button[title="Pause or resume the chart clock"]');
    await live.click(); await page.waitForTimeout(500); await live.click();
    await page.getByTitle("Bar Replay").click();
    await page.getByRole('button',{name:'Step',exact:true}).click();
    await page.getByTitle("Bar Replay").click();
    result.checks.push("pause, replay step, paper ticket");
    await page.getByRole('button',{name:'Products',exact:true}).click();
    await page.locator('.studio-products-menu').getByRole('button',{name:'DOM',exact:true}).click();
    const depth=page.locator('#topstepx-dom-panel');
    await depth.getByText('Binance',{exact:true}).waitFor();
    await depth.locator('.dom-ask').first().click();
    await page.locator('#ticket-entry').waitFor();
    assert.equal(await page.locator('#ticket-entry').inputValue(),'101');
    result.checks.push('source depth and DOM order draft');
   }
   await context.close();
   if(video){const file=await video.path();fs.renameSync(file,out+"/gate4-workflow.webm");}
  }
  {
   const context=await browser.newContext({locale:"en-US"});
   const page=await context.newPage();
   await page.route('**/*',r=>new URL(r.request().url()).origin===url?r.continue():r.abort());
   await page.routeWebSocket('**/*',ws=>ws.close());
   await page.goto(url);
   await page.locator('#rail-tab-overview').click();
   await page.getByRole('tab',{name:'Preflight',exact:true}).click();
   await page.getByRole('heading',{name:'Goal setup guide'}).waitFor();
   await page.locator('#preflight-goal').selectOption('train_rl');
   await page.getByRole('button',{name:/Copy command/}).first().waitFor();
   await page.locator('#preflight-goal').selectOption('browse_studies');
   result.checks.push('preflight goal guidance and diagnostic command');
   await page.getByRole('tab',{name:'Operations',exact:true}).click();
   await page.getByText('Host device average, including other workloads.',{exact:true}).waitFor();
   result.checks.push('GPU observation scope is visible');
   await page.locator('#rail-tab-settings').click();
   await page.locator('#settings-nav-privacy').click();
   await page.locator('#studio-language').selectOption('vi');
   await page.getByText('Ngôn ngữ',{exact:true}).waitFor();
   assert.equal(await page.locator('html').getAttribute('lang'),'vi');
   assert.equal(await page.locator('#rail-tab-terminal').getAttribute('aria-label'),'Phòng giao dịch');
   await page.locator('#settings-nav-hotkeys').click();
   await page.getByRole('button',{name:'Gán lại',exact:true}).first().click();
   await page.getByText('Nhấn tổ hợp phím...',{exact:true}).waitFor();
   await page.getByRole('button',{name:'Đang lắng nghe...',exact:true}).waitFor();
   await page.locator('#settings-nav-privacy').click();
   await page.route('**/api/train/preview',r=>r.fulfill({status:400,contentType:'application/json',body:JSON.stringify({error:'fixture failure'})}));
   await page.locator('#rail-tab-train').click();
   await page.locator('#btn-train-preview').click();
   await page.getByText('Lỗi xem trước: fixture failure',{exact:true}).waitFor();
   await page.locator('#rail-tab-settings').click();
   await page.locator('#settings-nav-privacy').click();
   await page.locator('#studio-language').selectOption('en');
   await page.locator('#rail-tab-train').click();
   await page.getByText('Preview error: fixture failure',{exact:true}).waitFor();
   await page.locator('#rail-tab-settings').click();
   await page.locator('#settings-nav-privacy').click();
   await page.locator('#studio-language').selectOption('vi');
   result.checks.push("localized hotkey and retained preview message across language changes");
   await page.reload();
   await page.locator('#settings-nav-privacy').click();
   assert.equal(await page.locator('#studio-language').inputValue(),'vi');
   const second=await context.newPage();
   await second.route('**/*',r=>new URL(r.request().url()).origin===url?r.continue():r.abort());
   await second.routeWebSocket('**/*',ws=>ws.close());
   await second.goto(url);
   await second.locator('#rail-tab-settings').click();
   await second.locator('#settings-nav-privacy').click();
   assert.equal(await second.locator('#studio-language').inputValue(),'vi');
   await second.locator('#studio-language').selectOption('en');
   await page.getByText('Language',{exact:true}).waitFor();
   await second.close();
   assert.equal(await page.locator('html').getAttribute('lang'),'en');
   result.checks.push("language setting, translation and persistence");
   await context.close();
  }
  assert.deepEqual(result.errors, [], "Browser console or HTTP errors");
  assert.equal(result.viewports.length, 4, "Expected all four viewports");
  assert.ok(result.checks.includes("pause, replay step, paper ticket"));
 } finally {
  await browser.close(); fs.writeFileSync(out+'/gate4-browser.json',JSON.stringify(result,null,2)); console.log(JSON.stringify(result));
 }
})().catch(e=>{console.error(e);process.exitCode=1});
