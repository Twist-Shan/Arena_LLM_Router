"""Pre-render TeX to HTML + accessible MathML. The reader needs no network or math runtime."""
import base64
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
TEX=re.compile(r'\\\((.+?)\\\)|\\\[(.+?)\\\]')


def key(m):
    return (html.unescape(m.group(1) or m.group(2)), bool(m.group(2)))


def typeset(report):
    with ZipFile(HERE/'katex-0.16.22.zip') as package:
        license_text=package.read('LICENSE').decode()
        css=package.read('katex.min.css').decode()
        def font(m):
            data=base64.b64encode(package.read(m[1])).decode()
            return f'src:url(data:font/woff2;base64,{data}) format("woff2")'
        css,n=re.subn(r'src:url\(fonts/([^)]*\.woff2)\)[^}]*',font,css)
        assert n==20 and 'url(fonts/' not in css
        js=package.read('katex.min.js').decode()
    items=list(dict.fromkeys(key(m) for m in TEX.finditer(report)))
    # Send the bundled distribution and the document's literal TeX through stdin.
    app=js+'\n;const formulas='+json.dumps(items,ensure_ascii=True)+r""";
    const result=formulas.map(([source,displayMode])=>{
      try {
        return module.exports.renderToString(source,{
            displayMode,throwOnError:true,strict:"error",trust:false,output:"htmlAndMathml"
        });
      } catch (e) {
        console.error(source,e.message);
        process.exit(2);
      }
    });
    process.stdout.write(JSON.stringify(result));
    """
    node=shutil.which('node')
    if not node:
        raise RuntimeError('Node.js is required only when rebuilding the mathematical report.')
    out=subprocess.run([node,'-'],input=app.encode(),capture_output=True)
    if out.returncode:
        raise ValueError(out.stderr.decode(errors='replace')[-1500:])
    converted=dict(zip(items,json.loads(out.stdout),strict=True))
    report=TEX.sub(lambda m: converted[key(m)],report)
    css+='\n'+(HERE/'math_layout.css').read_text('utf8')
    return report.replace('</style>',css+'\n</style>\n<!-- KaTeX 0.16.22\n'+license_text+' -->',1)
