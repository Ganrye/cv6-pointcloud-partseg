"""Export a GitHub Pages viewer that reads a user-selected gallery locally."""
from tools.viewer.export_p3_html import ROOT, standalone_template


PICKER = """
<style>
#picker{max-width:540px;width:92%;margin:clamp(32px,19vh,200px) auto;padding:36px 24px;
  background:white;border:1px solid var(--line);border-radius:20px;text-align:center}
#picker h1{font:700 clamp(25px,5vw,34px)/1.4 var(--kai);margin:0 0 12px}
#picker p{color:#506884;line-height:1.8}
#picker button{margin:24px 0 8px;background:var(--blue);color:white;padding:0 24px;height:46px}
#picker #notice{font-size:15px;min-height:1.8em}
#picker #notice.failed{color:#b44039}
</style>
<section id="picker">
  <h1>点云部件分割对照</h1>
  <p>选择全量版或现场演示版 HTML，<br>同步查看真实标注、基线模型和最终结果。</p>
  <input type="file" id="sourceFile" accept=".html" hidden>
  <button id="browse">选择本地点云文件</button>
  <p id="notice" role="status">文件只在本机浏览器内读取，不会上传。</p>
</section>
<main hidden>"""

# Read the two data block formats written by write_data, never execute imported HTML.
IMPORTER = r"""<script>
let clouds;
function cloudData(index){return clouds[index]}
function readGallery(text){
  const index=/<script id="gallery-index" type="application\/json">([^<]+)<\/script>/.exec(text);
  if(!index)throw Error('请选择由本项目导出的点云 HTML 文件。');
  const data=JSON.parse(index[1]), blocks=[];
  const pattern=/<script id="cloud-(\d+)" type="application\/octet-stream">([A-Za-z0-9+/=]+)<\/script>/g;
  for(const match of text.matchAll(pattern))blocks[Number(match[1])]=match[2];
  if(!data.objects?.length || !data.pairs?.length || !data.parts?.length ||
     data.objects.length!==blocks.length ||
     data.objects.some((r,i)=>!blocks[i] || typeof r.object_id!=='string' ||
       !Object.hasOwn(names,r.category) || !Array.isArray(r.scores) || !Array.isArray(r.changes)) ||
     data.parts.some(p=>!partNames[p.part] || !Array.isArray(p.stats)))
    throw Error('数据不完整，请重新选择点云文件。');
  clouds=blocks;
  return data;
}
function loadMetadata(){
  return new Promise(resolve=>{
    const file=$('sourceFile'), button=$('browse'), notice=$('notice');
    button.onclick=()=>file.click();
    file.onchange=async()=>{
      const source=file.files[0];
      if(!source)return;
      file.value='';
      button.disabled=true;
      notice.className='';
      notice.textContent='正在读取点云…';
      try{
        const data=readGallery(await source.text());
        $('picker').remove();
        document.querySelector('main').hidden=false;
        resolve(data);
      }catch(e){
        notice.textContent=e.message;
        notice.className='failed';
        button.disabled=false;
      }
    };
  });
}
"""


def export_pages():
    head, tail = standalone_template()
    page = head.replace('<main>', PICKER) + IMPORTER + tail
    path = ROOT / 'deliverables/github-pages/index.html'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding='utf-8', newline='\n')
    print(f'{path.stat().st_size:,} bytes: {path}')


if __name__ == '__main__':
    export_pages()
