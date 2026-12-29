// Fase 10b: esegue nel gioco le stesse azioni del mondo simulato (mondo10.py) e riferisce ciò che si vede.
// Parla con Python una riga JSON alla volta: legge richieste da stdin, scrive risposte su stdout.
//   {"cmd":"arena","blocchi":[[r,c,"oak_log"],...],"lato":24}  costruisce l'arena e svuota l'inventario
//   {"cmd":"passo","tipo":"muovi|scava|mano|piazza|crea|fondi","arg":...}
// Ogni risposta è una riga che comincia con @@ (il resto dello stdout sono messaggi delle librerie) e porta: posizione (riga, colonna), oggetto in mano, inventario, blocchi visibili.
// Riga = z, colonna = x, il pavimento è a quota Y0 - 1.
//
// Uso: node ponte.js --porta 25565 [--versione 1.21.4] [--utente laboratorio] [--prova]
//   I comandi del server (setblock, tp, clear) passano dalla chat: il giocatore deve essere operatore.
//   --prova: il server è flying-squid (server_prova.js), che accetta comandi un po' diversi.
const { once } = require('events')
const readline = require('readline')
const { Vec3 } = require('vec3')
const mineflayer = require('mineflayer')

const arg = (n, d) => { const i = process.argv.indexOf('--' + n); return i < 0 ? d : process.argv[i + 1] }
const PROVA = process.argv.includes('--prova')
const VERSIONE = arg('versione', '1.21.4')
const UTENTE = arg('utente', 'laboratorio')
const Y0 = Number(arg('quota', 100))
const PORTATA = 3
const RAGGIO = 4
const DIR = { su: [-1, 0], 'giù': [1, 0], sinistra: [0, -1], destra: [0, 1] }
const aspetta = ms => new Promise(resolve => setTimeout(resolve, ms))
// stdout è riservato alle risposte
console.log = console.info = console.error

let bot
let direzione = 'giù'
let lato = 24

async function fino (cond, ms) {
  const t = Date.now()
  while (!cond()) {
    if (Date.now() - t > ms) return false
    await aspetta(25)
  }
  return true
}

const cella = () => { const p = bot.entity.position.floored(); return [p.z, p.x] }
const posto = (r, c) => new Vec3(c, Y0, r)
const blocco = (r, c) => bot.blockAt(posto(r, c))
const davanti = () => { const [r, c] = cella(); const d = DIR[direzione]; return [r + d[0], c + d[1]] }

function inventario () {
  const out = {}
  for (const i of bot.inventory.items()) out[i.name] = (out[i.name] || 0) + i.count
  return out
}

function osserva () {
  const [r, c] = cella()
  const vista = []
  for (let i = r - RAGGIO; i <= r + RAGGIO; i++) {
    for (let j = c - RAGGIO; j <= c + RAGGIO; j++) {
      if (i >= 0 && j >= 0 && i < lato && j < lato) vista.push([i, j, blocco(i, j)?.name ?? null])
    }
  }
  return { pos: [r, c], direzione, mano: bot.heldItem?.name ?? null, inventario: inventario(), vista }
}

// il più vicino tra i blocchi con quel nome entro PORTATA caselle, come nel mondo simulato
function stazione (nome) {
  const [r, c] = cella()
  for (let d = 1; d <= PORTATA; d++) {
    for (let i = r - d; i <= r + d; i++) for (let j = c - d; j <= c + d; j++) if (blocco(i, j)?.name === nome) return blocco(i, j)
  }
  return null
}

async function guarda () {
  const [r, c] = davanti()
  await bot.lookAt(new Vec3(c + 0.5, Y0 + 0.5, r + 0.5), true)
}

async function comando (testo) { bot.chat('/' + testo); await aspetta(PROVA ? 5 : 2) }

async function teletrasporta (r, c) {
  await comando(`tp ${UTENTE} ${c + 0.5} ${Y0} ${r + 0.5}`)
  await fino(() => Math.hypot(bot.entity.position.x - c - 0.5, bot.entity.position.z - r - 0.5) < 0.05, 1500)
}

const azioni = {
  async muovi (verso) {
    direzione = verso
    const [r, c] = cella()
    const [tr, tc] = davanti()
    await guarda()
    // cammina davvero: è il gioco a dire se si passa; poi si rimette al centro della casella
    bot.setControlState('forward', true)
    await fino(() => Math.hypot(bot.entity.position.x - tc - 0.5, bot.entity.position.z - tr - 0.5) < 0.2, 700)
    bot.setControlState('forward', false)
    const p = cella()
    const arrivato = p[0] === tr && p[1] === tc
    await teletrasporta(arrivato ? tr : r, arrivato ? tc : c)
  },
  async scava () {
    const [r, c] = davanti()
    const b = blocco(r, c)
    if (!b || b.name === 'air' || !bot.canDigBlock(b)) return
    const prima = JSON.stringify(inventario())
    await bot.dig(b, true)
    await fino(() => JSON.stringify(inventario()) !== prima, 1500) // il tempo di raccogliere ciò che cade
  },
  async mano (nome) {
    if (!nome) {
      if (bot.heldItem) await bot.unequip('hand')
      return
    }
    const i = bot.inventory.items().find(x => x.name === nome)
    if (i) await bot.equip(i, 'hand')
  },
  async piazza (nome) {
    const [r, c] = davanti()
    const i = bot.inventory.items().find(x => x.name === nome)
    if (!i || blocco(r, c)?.name !== 'air') return
    const prima = bot.heldItem?.name ?? null
    await bot.equip(i, 'hand')
    await bot.placeBlock(bot.blockAt(posto(r, c).offset(0, -1, 0)), new Vec3(0, 1, 0))
    await azioni.mano(prima)
  },
  async crea (nome) {
    const tavolo = stazione('crafting_table')
    const ricetta = bot.recipesFor(bot.registry.itemsByName[nome].id, null, 1, tavolo)[0]
    if (ricetta) await bot.craft(ricetta, 1, tavolo)
  },
  async fondi () {
    const f = stazione('furnace')
    const reg = bot.registry.itemsByName
    if (!f || !bot.inventory.items().some(i => i.name === 'raw_iron') || !bot.inventory.items().some(i => i.name === 'coal')) return
    const forno = await bot.openFurnace(f)
    try {
      await forno.putFuel(reg.coal.id, null, 1)
      await forno.putInput(reg.raw_iron.id, null, 1)
      if (await fino(() => forno.outputItem(), 15000)) await forno.takeOutput()
      if (forno.fuelItem()) await forno.takeFuel() // il forno era ancora caldo: il carbone torna indietro
    } finally { forno.close() }
  }
}

const richieste = {
  async arena ({ blocchi, lato: n }) {
    lato = n
    const m = n - 1
    if (PROVA) {
      for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) await comando(`setblock ${c} ${Y0 - 1} ${r} 1`)
      for (const [r, c, b] of blocchi) await comando(`setblock ${c} ${Y0} ${r} ${bot.registry.blocksByName[b].id}`)
    } else {
      await comando(`fill 0 ${Y0 - 1} 0 ${m} ${Y0 - 1} ${m} bedrock`)
      await comando(`fill 0 ${Y0} 0 ${m} ${Y0 + 3} ${m} air`)
      await comando(`kill @e[type=item]`)
      await comando(`clear ${UTENTE}`)
      for (const [r, c, b] of blocchi) await comando(`setblock ${c} ${Y0} ${r} ${b}`)
    }
    direzione = 'su'
    await teletrasporta(n >> 1, n >> 1)
    const ultimo = blocchi[blocchi.length - 1]
    const pronta = await fino(() => !ultimo || blocco(ultimo[0], ultimo[1])?.name === ultimo[2], 10000)
    return pronta ? {} : { errore: 'arena non costruita: il giocatore è operatore?' }
  },
  async passo ({ tipo, arg: x }) {
    const t = Date.now()
    try {
      await Promise.race([azioni[tipo](x), aspetta(20000).then(() => { throw new Error('tempo scaduto') })])
      return { ms: Date.now() - t }
    } catch (e) {
      return { ms: Date.now() - t, errore: String(e.message ?? e) }
    }
  },
  async osserva () { return {} }
}

async function main () {
  const porta = Number(arg('porta', 25565))
  bot = mineflayer.createBot({ host: arg('host', 'localhost'), port: porta, username: UTENTE, version: VERSIONE, auth: 'offline', viewDistance: 'tiny' })
  bot.on('kicked', m => { console.error('espulso', m); process.exit(1) })
  bot.on('error', e => console.error('errore', e))
  await once(bot, 'spawn')
  console.error('nel mondo')
  await Promise.race([bot.waitForChunksToLoad(), aspetta(10000)])
  const rl = readline.createInterface({ input: process.stdin })
  process.stdout.write('@@' + JSON.stringify({ pronto: true, versione: bot.version }) + '\n')
  for await (const riga of rl) {
    const q = JSON.parse(riga)
    const out = await richieste[q.cmd](q)
    process.stdout.write('@@' + JSON.stringify({ ...out, ...osserva() }) + '\n')
  }
  process.exit(0)
}
main().catch(e => { console.error(e); process.exit(1) })
