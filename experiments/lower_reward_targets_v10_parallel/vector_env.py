"""Spawned simulation workers. No actor/critic/optimizer runs in workers."""
import copy,multiprocessing as mp,signal,traceback

def _worker(pipe,world,cfg,seed,state):
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    try:
        from environment import Environment
        env=Environment(world,cfg,seed)
        if state is not None:
            env.load_state_dict(state);env.cfg=copy.deepcopy(cfg)
        if env.step_count>=cfg['episode_steps']:env.reset()
        pipe.send(('ok',(env.observation(),env.step_count)))
        while True:
            command,payload=pipe.recv()
            if command=='step':
                action,sources,epsilon,trace,*metadata=payload
                obs,reward,terminated,truncated,row=env.step(action);row.update(sources=sources,epsilon=epsilon)
                if metadata:row.update(metadata[0])
                summary=env.summary() if truncated else None
                rows=copy.deepcopy(env.rows) if truncated and trace else None
                pipe.send(('ok',(obs,reward,terminated,truncated,row,summary,rows)))
            elif command=='reset':pipe.send(('ok',env.reset()))
            elif command=='state':pipe.send(('ok',env.state_dict()))
            elif command=='close':pipe.send(('ok',None));break
            else:raise ValueError('unknown worker command')
    except (EOFError,BrokenPipeError):pass
    except BaseException:
        try:pipe.send(('error',traceback.format_exc()))
        except (EOFError,BrokenPipeError):pass
    finally:pipe.close()

class VectorEnv:
    def __init__(self,world,cfg,seeds,states=None,timeout=120.):
        self.context=mp.get_context('spawn');self.pipes=[];self.processes=[];self.timeout=timeout;self.closed=False
        try:
            for index,seed in enumerate(seeds):
                main,child=self.context.Pipe();state=states[index] if states else None
                process=self.context.Process(target=_worker,args=(child,world,cfg,seed,state),daemon=True)
                process.start();child.close();self.pipes.append(main);self.processes.append(process)
            initial=[self._receive(i) for i in range(len(seeds))]
            self.observations=[r[0] for r in initial];self.episode_steps=[r[1] for r in initial]
        except BaseException:self.close();raise

    def _receive(self,i):
        if not self.pipes[i].poll(self.timeout):raise TimeoutError(f'Environment worker{i} did not respond within{self.timeout}s')
        status,value=self.pipes[i].recv()
        if status!='ok':raise RuntimeError(f'Environment worker{i} failed:\n{value}')
        return value

    def step(self,payloads):
        for pipe,payload in zip(self.pipes,payloads):pipe.send(('step',payload))
        results=[self._receive(i) for i in range(len(payloads))]
        self.episode_steps=[r[4]['step'] for r in results]
        return results

    def reset(self,ids):
        for i in ids:self.pipes[i].send(('reset',None))
        result={i:self._receive(i) for i in ids}
        for i in ids:self.episode_steps[i]=0
        return result

    def states(self):
        for pipe in self.pipes:pipe.send(('state',None))
        return [self._receive(i) for i in range(len(self.pipes))]

    def close(self):
        if self.closed:return
        self.closed=True
        for p,proc in zip(self.pipes,self.processes):
            if proc.is_alive():
                try:p.send(('close',None))
                except (BrokenPipeError,EOFError,OSError):pass
        for p,proc in zip(self.pipes,self.processes):
            proc.join(timeout=3.)
            if proc.is_alive():proc.terminate();proc.join(timeout=3.)
            p.close()
