import { closeAll } from './harness'
const groups: Record<string, () => Promise<{ run: () => Promise<void> }>> = {
  g1: () => import('./g1_accounts'),
  g2: () => import('./g2_data'),
  g3: () => import('./g3_training'),
  g4: () => import('./g4_admin'),
  g4b: async () => ({ run: (await import('./g4_admin')).runDisable }),
  g1c: () => import('./g1c_revoke'),
  g6: () => import('./g6_load'),
  g5: () => import('./g5_scenarios'),
  g5b: () => import('./g5b_scenarios'),
}
const name = process.argv[2]
if (!groups[name]) { console.log('groups:', Object.keys(groups).join(' ')); process.exit(1) }
const mod = await groups[name]()
try { await mod.run() } finally { await closeAll() }
