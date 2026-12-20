// Optional browser check. Start both Streamlit apps before running this file.
const { chromium } = require('playwright-core')
const path = require('node:path')
const fs = require('node:fs')
async function main() {
 const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_BIN})
 const out=path.resolve('build/screenshots')
 fs.mkdirSync(out,{recursive:true})
 try {
   const page=await browser.newPage({viewport:{width:1480,height:1020},deviceScaleFactor:1.5})
   page.setDefaultTimeout(45000)
   async function save(name) {
     await page.waitForTimeout(1800)
     if (await page.locator('[data-testid="stException"]').count()) throw Error('Streamlit exception: '+name)
     const body=await page.locator('body').innerText()
     if (/([a-z]:[\\/]|\/home\/|\/Users\/)/i.test(body)) throw Error('Absolute path in '+name)
     await page.screenshot({path:path.join(out,name+'.png')})
     console.log('OK',name)
   }
   await page.goto('http://127.0.0.1:8642')
   await page.getByText('Event F1 trước và sau khi loại cửa sổ trùng').first().waitFor()
   await page.locator('[data-testid=stVegaLiteChart] canvas, .vega-embed canvas, .vega-embed svg').first().waitFor()
   await page.waitForTimeout(3500)
   await save('so_sanh')
   for (const [label,id] of [['Năm phiên kiểm tra','nam_phien'],['Dự báo GRU42','phat_hien'],['Thống kê ghép cặp','thong_ke']]){
      await page.getByRole('tab',{name:label}).click()
      if(id==='phat_hien')await page.getByText('1.131595',{exact:true}).first().waitFor()
      await save(id)
      if(id==='phat_hien'){
        for(const [text,score,name] of [['Bỏ sót','1.048110','bo_sot'],['Báo giả','1.118095','bao_gia']]){
          await page.getByText(text,{exact:true}).first().click()
          await page.getByText(score,{exact:true}).first().waitFor()
          await save(name)
        }
      }
   }
   await page.goto('http://127.0.0.1:8641')
   for (const [id,title] of [['models','Comparative Model Performance'],['attacks','Attack Event Catalog'],['errors','Error Analysis']]){
     await page.locator('.st-key-nav_'+id+' button').click()
     await page.getByText(title,{exact:false}).first().waitFor()
     await save('dashboard_'+id)
   }
 } finally {await browser.close()}
}
main().catch(e=>{console.error(e.message);process.exitCode=1})
