async (page) => {
  const errors=[],requests=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url());});
  await page.context().setOffline(true);
  await page.reload();
  await page.waitForFunction(()=>Boolean(window.atomlensViewer));
  await page.evaluate(()=>window.__viewerTestData=JSON.parse(document.getElementById('atomlens-data').textContent));
  const assert=(v,msg)=>{if(!v)throw new Error(msg);};
  const materials=['SrMnO3','LaMnO3','CsPbI3'];
  const models=await page.getByLabel('原模型权重',{exact:true}).locator('option').evaluateAll(es=>es.map(e=>e.value));
  assert(models.length===16,'Missing model');
  let checked=0,geometricChecks=0;
  for(const material of materials){
    await page.getByLabel('材料',{exact:true}).selectOption(material);
    const samples=await page.getByLabel('结构与来源',{exact:true}).locator('option').evaluateAll(es=>es.map(e=>e.value));
    assert(samples.length===(material==='CsPbI3'?18:12),'Missing material structure');
    for(const sample of samples){
      await page.getByLabel('结构与来源',{exact:true}).selectOption(sample);
      for(const model of models){
        await page.getByLabel('原模型权重',{exact:true}).selectOption(model);
        const result=await page.evaluate(({sample,model})=>{
          const D=window.__viewerTestData,s=window.atomlensViewer.getCurrent(),c=D.cases.find(c=>c.sample===Number(sample)&&c.model===model),g=D.graphs[c.graph],structure=D.structures[c.sample];
          if(s.sample!==Number(sample)||s.model!==model||s.selected!==-1)throw Error('Stale case');
          if(document.querySelector('#fatal').style.display==='block')throw Error('Fatal UI error');
          if(Number(document.querySelector('[data-edge]').dataset.edge)!==c.sets.top[0])throw Error('Wrong original ranking');
          if(!document.querySelector('#originalGrid').textContent.includes(`原 ${c.integration_points} 点`))throw Error('Wrong grid label');
          if(s.visibleEdges.length!==new Set([...c.sets.top,...c.sets.nearest]).size)throw Error('Wrong edge union');
          const cells=[...document.querySelectorAll('#metricRows tr')][2].querySelectorAll('td');
          for(const [i,name] of ['top','nearest'].entries())if(Math.abs(Number(cells[i+1].textContent)-Math.abs(c.metrics[name].global_minus_endpoint_129_eV))>5.1e-6)throw Error('Wrong displayed gap');
          if(document.querySelector('#pathChart').innerHTML.includes('NaN'))throw Error('Nonfinite chart');
          for(const i of s.visibleEdges){const e=window.atomlensViewer.geometryEndpoint(i),[a]=g.keys[i],v=e.map((x,k)=>x-structure.positions[a][k]);if(Math.abs(Math.hypot(...v)-g.distances[i])>1e-9)throw Error('Periodic endpoint mismatch');}
          return s.visibleEdges.length;
        },{sample,model});
        checked++;geometricChecks+=result;
      }
    }
  }
  assert(checked===672,'Incomplete UI matrix');
  await page.getByLabel('材料',{exact:true}).selectOption('LaMnO3');
  await page.getByLabel('原模型权重',{exact:true}).selectOption('frozen_mace');
  const edge=await page.locator('#edgeRows [data-edge]').evaluateAll(es=>{const D=window.__viewerTestData,c=D.cases.find(c=>c.sample===12&&c.model==='frozen_mace'),g=D.graphs[c.graph];return es.map(e=>Number(e.dataset.edge)).find(i=>g.keys[i][2].some(x=>x!==0));});
  assert(edge!==undefined,'No periodic edge in visible ranking');
  await page.locator(`[data-edge="${edge}"]`).click();
  assert((await page.evaluate(()=>window.atomlensViewer.getCurrent())).selected===edge,'Edge selection failed');
  assert((await page.locator('#edgeDetail').innerText()).includes('S = ['),'Missing periodic image detail');
  for(const mode of ['top','nearest','union']){
    await page.getByLabel('显示边集合',{exact:true}).selectOption(mode);
    const s=await page.evaluate(()=>window.atomlensViewer.getCurrent());
    assert(s.visibleEdges.length===(mode==='union'?20:10),'Display-set switch failed');
  }
  await page.getByLabel('原子编号',{exact:true}).check();
  const before=await page.locator('#structureCanvas').evaluate(e=>e.toDataURL());
  await page.locator('#structureCanvas').focus();await page.keyboard.press('ArrowRight');
  const after=await page.locator('#structureCanvas').evaluate(e=>e.toDataURL());assert(before!==after,'Keyboard rotation failed');
  const box=await page.locator('#structureCanvas').boundingBox();
  await page.mouse.move(box.x+box.width/2,box.y+box.height/2);await page.mouse.down();await page.mouse.move(box.x+box.width/2+60,box.y+box.height/2+25,{steps:6});await page.mouse.up();
  const dragged=await page.locator('#structureCanvas').evaluate(e=>e.toDataURL());assert(after!==dragged,'Pointer rotation failed');
  await page.getByRole('button',{name:'重置视角',exact:true}).click();await page.getByLabel('原子编号',{exact:true}).uncheck();
  await page.getByLabel('筛选元素或原子编号',{exact:true}).fill('ZZZZ');assert(await page.locator('#edgeRows tr').count()===0,'Empty filter failed');
  await page.getByLabel('筛选元素或原子编号',{exact:true}).fill('Mn');assert((await page.locator('#edgeRows tr').count())>0,'Element filter empty');assert((await page.locator('#edgeRows').innerText()).includes('Mn'),'Wrong filtered species');
  await page.getByLabel('筛选元素或原子编号',{exact:true}).fill('');
  await page.getByRole('button',{name:'下一页',exact:true}).click();assert((await page.locator('#pageInfo').innerText()).includes('第 2 /'),'Pagination failed');
  await page.getByRole('button',{name:'上一页',exact:true}).click();
  await page.getByLabel('边排序',{exact:true}).selectOption('distance');
  const distances=await page.locator('#edgeRows tr').evaluateAll(es=>es.map(e=>Number(e.children[3].textContent)));
  assert(distances.every((v,i)=>i===0||v>=distances[i-1]),'Distance sort failed');
  await page.getByLabel('边排序',{exact:true}).selectOption('attribution');
  let downloadPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出当前数据',exact:true}).click();let download=await downloadPromise;await download.saveAs('D:/26autumn/srt/output/playwright/atomlens_attribution_20261119/case_export.json');
  downloadPromise=page.waitForEvent('download');await page.getByRole('button',{name:'导出结构图',exact:true}).click();download=await downloadPromise;await download.saveAs('D:/26autumn/srt/output/playwright/atomlens_attribution_20261119/structure_export.png');
  await page.setViewportSize({width:1440,height:1080});await page.evaluate(()=>scrollTo(0,0));
  await page.screenshot({path:'D:/26autumn/srt/output/playwright/atomlens_attribution_20261119/desktop_final.png',fullPage:true});
  await page.setViewportSize({width:390,height:844});await page.evaluate(()=>scrollTo(0,0));
  const width=await page.evaluate(()=>({viewport:innerWidth,document:document.documentElement.scrollWidth}));assert(width.document<=width.viewport,'Mobile page overflows horizontally');
  await page.screenshot({path:'D:/26autumn/srt/output/playwright/atomlens_attribution_20261119/mobile_final.png',fullPage:true});
  assert(errors.length===0,'Browser runtime errors: '+errors.join(';'));
  assert(requests.length===0,'Unexpected external network use');
  return {checked_cases:checked,periodic_endpoint_checks:geometricChecks,models:models.length,structures:42,offline_file_reload:true,network_requests:requests,errors,selection_filter_sort_pagination_rotation_downloads_passed:true,mobile_viewport:width};
}
