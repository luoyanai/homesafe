#!/usr/bin/env python3
"""Read-only localhost viewer for a separate saved-policy native preview."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

PAGE = r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>机器人策略实时预览</title><style>body{margin:0;background:#101721;color:#e5edf5;font:16px system-ui}main{max-width:1000px;margin:auto;padding:20px}h1{font-size:23px}p{color:#b5c4d2;line-height:1.6}img{width:100%;background:#080d13;border-radius:12px}#state{white-space:pre-wrap}small{overflow-wrap:anywhere;color:#92a5b7}</style><main><h1>机器人策略实时预览</h1><p>真实 Isaac / PhysX 仿真 · 固定已保存策略 · 单环境 CPU 推理<br>4096 环境训练在独立进程继续；此画面不随每次训练更新替换权重。</p><img id="frame" alt="等待原生仿真首帧"><p id="state">正在初始化原生仿真…</p><p id="training"></p><small id="checkpoint"></small></main><script>
const frame=document.getElementById('frame');let loading=false;
async function refresh(){if(!loading){loading=true;const next=new Image();next.onload=()=>{frame.src=next.src;loading=false};next.onerror=()=>{loading=false};next.src='/latest_frame.jpg?t='+Date.now()}
try{const s=await(await fetch('/state?t='+Date.now())).json();const stale=s.updated_utc&&(Date.now()-Date.parse(s.updated_utc)>10000);document.getElementById('state').textContent=(s.status==='playing'?(stale?'画面暂未更新':'实时预览中'):s.status==='completed'?'预览已结束，保留最后画面':s.status==='failed'?'预览已停止，保留最后画面':'正在初始化原生仿真…')+'\n仿真时间 '+(s.simulated_seconds??0).toFixed(2)+' s · 阶段 '+JSON.stringify(s.phase??'—')+' · 路点 '+JSON.stringify(s.waypoint??'—')+' · 第 '+(s.episode??'—')+' 次尝试';document.getElementById('checkpoint').textContent='固定检查点：'+(s.checkpoint??'初始化中');}catch(e){}
try{const t=await(await fetch('/training?t='+Date.now())).json();document.getElementById('training').textContent='独立训练：'+t.status+' · '+t.num_envs+' 环境 · 当前技能 '+t.active_skill;}catch(e){}
}refresh();setInterval(refresh,100);
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview_dir', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    training = Path(__file__).resolve().parent/'CURRENT_RIGHT_BOTTLE_RUN.json'

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path.split('?', 1)[0]
            if route == '/':
                data, kind = PAGE.encode(), 'text/html; charset=utf-8'
            elif route in ('/state', '/training', '/latest_frame.jpg'):
                path = {'/state': args.preview_dir/'live_state.json', '/training': training,
                        '/latest_frame.jpg': args.preview_dir/'latest_frame.jpg'}[route]
                try:
                    data = path.read_bytes()
                except FileNotFoundError:
                    if route == '/state':
                        data = json.dumps({'status': 'initializing'}).encode()
                    else:
                        self.send_error(404);return
                kind = 'image/jpeg' if route.endswith('.jpg') else 'application/json'
            else:
                self.send_error(404);return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers();self.wfile.write(data)

        def log_message(self, *unused):
            pass

    print(f'RIGHT_BOTTLE_LIVE http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
