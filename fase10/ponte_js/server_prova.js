// Server di prova flying-squid (aperto, senza file di Mojang). NON applica le regole di Minecraft: niente ricette,
// niente attrezzi necessari. Serve solo a controllare che il ponte si colleghi, legga i blocchi, cammini e scavi.
// Uso: node server_prova.js PORTA
const squid = require('flying-squid')
squid.createMCServer({
  motd: 'prova', port: Number(process.argv[2] || 25565), 'max-players': 2, 'online-mode': false, logging: false,
  gameMode: 0, difficulty: 0, generation: { name: 'superflat', options: {} }, kickTimeout: 10000, plugins: {},
  modpe: false, 'view-distance': 3, 'everybody-op': true, 'max-entities': 100, version: '1.21.4',
  'player-list-text': { header: { text: '' }, footer: { text: '' } }
}).on('listening', () => console.log('PRONTO'))
