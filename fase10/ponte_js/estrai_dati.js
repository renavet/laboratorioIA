// Estrae da minecraft-data (1.21.4) i fatti che servono al mondo simulato: ricette, attrezzi, materiali, durata.
// Uso: node estrai_dati.js > ../dati_1.21.4.json
const d = require('minecraft-data')('1.21.4')
const nome = i => d.items[i.id ?? i].name
const BLOCCHI = ['oak_log', 'stone', 'cobblestone', 'coal_ore', 'iron_ore', 'diamond_ore', 'dirt', 'sand', 'obsidian',
  'bedrock', 'crafting_table', 'furnace']
const RICETTE = ['oak_planks', 'stick', 'crafting_table', 'wooden_pickaxe', 'stone_pickaxe', 'furnace', 'torch',
  'iron_pickaxe', 'diamond_pickaxe']
// solo le varianti fatte con gli oggetti presenti nel mondo
const PRESENTI = new Set(['oak_log', 'oak_planks', 'stick', 'cobblestone', 'coal', 'iron_ingot', 'diamond'])
const out = { versione: '1.21.4', blocchi: {}, ricette: {}, durata: {} }
for (const n of BLOCCHI) {
  const b = d.blocksByName[n]
  out.blocchi[n] = { scavabile: b.diggable, lascia: b.drops.map(nome),
    attrezzi: b.harvestTools ? Object.keys(b.harvestTools).map(i => d.items[i].name) : null }
}
for (const n of RICETTE) {
  for (const r of d.recipes[d.itemsByName[n].id]) {
    const ing = {}
    for (const i of (r.ingredients || r.inShape.flat())) if (i != null) ing[nome(i)] = (ing[nome(i)] || 0) + 1
    if (!Object.keys(ing).every(k => PRESENTI.has(k))) continue
    const alta = r.inShape ? r.inShape.length : 1
    const larga = r.inShape ? Math.max(...r.inShape.map(x => x.length)) : 1
    out.ricette[n] = { ingredienti: ing, quanti: r.result.count, tavolo: alta > 2 || larga > 2 }
    break
  }
}
for (const n of ['wooden', 'stone', 'iron', 'diamond']) {
  out.durata[n + '_pickaxe'] = d.itemsByName[n + '_pickaxe'].maxDurability
}
console.log(JSON.stringify(out, null, 1))
