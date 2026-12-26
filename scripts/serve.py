"""Optional local Kaixin action-ranking endpoint, no upstream model and no game access."""
import json,math,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from mc_basics import score,action_type,ROOT
NAME='Kaixin'
POLICY=json.loads((ROOT/'candidate/policy.json').read_text(encoding='utf8'))
from train_survival import rank
from survival_school import ROOT as BASE,task,slots,squash,RELEVANT,complete,moves
V3='Kaixin-survival-v3'
SURVIVAL=json.loads((BASE/'models/survival-v3/policy.json').read_text('utf8'))
def choose(state,model=NAME):
    choices=state.get('choices',{})
    if not isinstance(choices,(list,dict)) or not choices or len(choices)>256:raise ValueError()
    if not all(isinstance(k,str) for k in choices):raise ValueError()
    if 'test' in state or any(k in choices for k in ('pass','fail','inconclusive')):raise ValueError('no verdicts')
    def pause():
        if 'pause' not in choices:raise ValueError('no safe action')
        return 'pause'
    if state.get('threat') or state.get('health',0)<14 or state.get('hunger',0)<9:return pause()
    if any(k in choices for k in ('return','recover','shore','defend','douse','retreat','thaw','eat','retrieve')):return pause()
    if model==V3:
        obs=dict(state,choices=list(choices))
        g=task(obs)
        if g=='pickup':
            allowed={'pickup_log'}
        elif g in RELEVANT:
            v=slots(obs)
            if complete(g,v,None):return pause()
            allowed=RELEVANT[g].intersection(moves(v))
        else:return pause()
        obs['choices']=[a for a in choices if squash(a) in allowed]
        result=rank(SURVIVAL,obs)
        if not result or not math.isfinite(result[1]) or result[1]<.75:return pause()
        return result[0]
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
        self.reply(200,dict(object='list',data=[dict(id=m,object='model',owned_by='local') for m in (NAME,V3)]))
    def do_POST(self):
        if self.path!='/v1/chat/completions':return self.reply(404,{})
        try:
            n=int(self.headers.get('Content-Length',0))
            if not 0<n<=262144:raise ValueError()
            body=json.loads(self.rfile.read(n))
            if body['model'] not in (NAME,V3):raise ValueError()
            content=body['messages'][-1]['content']
            goal='progress' if content=='Connection test' else choose(json.loads(content),body['model'])
            msg=dict(role='assistant',content=json.dumps(dict(goal=goal)))
            self.reply(200,dict(model=body['model'],object='chat.completion',choices=[dict(index=0,finish_reason='stop',message=msg)]))
        except (ValueError,TypeError,KeyError,IndexError,AttributeError,OverflowError,RecursionError):
            self.reply(422,{'error':{'message':'Kaixin only supports basic action choices.'}})
if __name__=='__main__':
    with ThreadingHTTPServer(('127.0.0.1',18975),Local) as server:
        print('Kaixin  http://127.0.0.1:18975/v1/chat/completions   Ctrl+C to stop',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
