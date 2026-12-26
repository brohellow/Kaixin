"""Optional local Kaixin action-ranking endpoint, no upstream model and no game access."""
import json,math,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from mc_basics import score,action_type,ROOT
NAME='Kaixin'
POLICY=json.loads((ROOT/'candidate/policy.json').read_text(encoding='utf8'))
def choose(state):
    choices=state.get('choices',{})
    if not isinstance(choices,(list,dict)) or not choices or len(choices)>256:raise ValueError()
    if not all(isinstance(k,str) for k in choices):raise ValueError()
    if 'test' in state or any(k in choices for k in ('pass','fail','inconclusive')):raise ValueError('no verdicts')
    def pause():
        if 'pause' not in choices:raise ValueError('no safe action')
        return 'pause'
    if state.get('threat') or state.get('health',0)<14 or state.get('hunger',0)<9:return pause()
    if any(k in choices for k in ('return','recover','shore','defend','douse','retreat','thaw','eat','retrieve')):return pause()
    candidates=[k for k in choices if action_type(k) in POLICY['actions']]
    if not candidates:return pause()
    obs=dict(goal=str(state.get('goal') or state.get('stage','')),inventory=state.get('inventory',{}),
             light=state.get('light',0),health=state['health'],hunger=state['hunger'],choices=candidates,
             distance=state.get('distance',{}))
    answer=score(POLICY,obs)
    if not answer['suggestion'] or not math.isfinite(answer['score']) or answer['score']<.75:return pause()
    return answer['suggestion']
class Local(BaseHTTPRequestHandler):
    def log_message(self,*_):pass
    def reply(self,code,data):
        body=json.dumps(data).encode()
        self.send_response(code);self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if self.path!='/v1/models':return self.reply(404,{})
        self.reply(200,dict(object='list',data=[dict(id=NAME,object='model',owned_by='local')]))
    def do_POST(self):
        if self.path!='/v1/chat/completions':return self.reply(404,{})
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=262144:raise ValueError()
            body=json.loads(self.rfile.read(n))
            if body['model']!=NAME:raise ValueError()
            content=body['messages'][-1]['content']
            goal='progress' if content=='Connection test' else choose(json.loads(content))
            msg=dict(role='assistant',content=json.dumps(dict(goal=goal)))
            self.reply(200,dict(model=NAME,object='chat.completion',choices=[dict(index=0,finish_reason='stop',message=msg)]))
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError,RecursionError):
            self.reply(422,{'error':{'message':'Kaixin only supports basic action choices.'}})
if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',18975),Local) as server:
        print('Kaixin  http://127.0.0.1:18975/v1/chat/completions   Ctrl+C to stop',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
