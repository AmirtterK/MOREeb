const ws = new WebSocket('ws://127.0.0.1:8000/ws')
const t0 = Date.now(); let last = 0
ws.onopen = () => { ws.send(JSON.stringify({cmd:'set_speed', speed:0})); ws.send(JSON.stringify({cmd:'start'})) }
ws.onmessage = (e) => {
  const m = JSON.parse(e.data)
  if (m.type === 'stats' && Date.now() - last > 15000) { last = Date.now()
    console.log(`${((Date.now()-t0)/1000).toFixed(0)}s steps=${m.total_steps} eps=${m.episodes} success=${m.success_rate==null?'-':(m.success_rate*100).toFixed(0)+'%'} elev=${m.recent_max_elev==null?'-':m.recent_max_elev.toFixed(1)} status=${m.status} sps=${m.env_steps_per_sec.toFixed(0)}`) }
  if (m.type === 'notice') console.log('NOTICE:', m.message)
  if (m.type === 'status' && m.status === 'completed') { console.log(`COMPLETED after ${((Date.now()-t0)/1000).toFixed(0)}s`); setTimeout(()=>process.exit(0), 500) }
}
setTimeout(() => { console.log('timeout 240s'); process.exit(0) }, 240000)
