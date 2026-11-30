local dir = arg[0]:match('^(.*)[/\\]') or '.'
local T = dofile(dir .. '/testlib.lua')
local rig = require('beamngEarth/airfieldsignals')

local function cam(x, y, z) return { x = x, y = y, z = z } end
local function row(kind, a, id, system, x, y, z, yaw, group)
  return { group or 'afl_white', x or 0, y or 0, z or 0, yaw or 0, 1, 1, 0,
    kind, a, id or kind .. ':0', system or kind }
end
local function colour(r, time, camera, night) return rig.appearance(r, time, camera, night) end
local front, back = cam(0, 100, 0), cam(0, -100, 0)

local angles = { 3.5, 19 / 6, 17 / 6, 2.5 }
for _, facing in ipairs({ 0, 180 }) do
  local sign = facing == 0 and 1 or -1
  for _, night in ipairs({ false, true }) do
    for expected, angle in ipairs({ 2.4, 2.6, 3.0, 3.3, 3.6 }) do
      local white = 0
      for index, switch in ipairs(angles) do
        local unit = row('papi', switch, 'papi:' .. index, 'papi', index * 9, 0, 35, facing)
        local camera = cam(unit[2], sign * 1000, 35 + 1000 * math.tan(math.rad(angle)))
        local shown = colour(unit, 0.33, camera, night)
        T.check(shown == 'red' or shown == 'white', 'The camera in the PAPI sector sees each lens.')
        if shown == 'white' then white = white + 1 end
      end
      T.check(white == expected - 1, ('PAPI at %.1f degrees on heading %d, night %s: %d white'):format(angle, facing, tostring(night), white))
    end
  end
end
local papi = row('papi', 19 / 6, nil, nil, 0, 0, 150)
local switchZ = 150 + 1000 * math.tan(math.rad(papi[10]))
T.check(colour(papi, 0, cam(0, 1000, switchZ), false) == 'white', 'The exact PAPI switch angle is white.')
T.check(colour(papi, 0, cam(0, 1000, switchZ - 1e-8), false) == 'red', 'Below the PAPI switch angle is red.')
local papiSide = 1000 * math.tan(math.rad(10))
T.check(colour(papi, 0, cam(-papiSide, 1000, switchZ), true) ~= nil, 'The PAPI sector includes its 10-degree boundary.')
T.check(colour(papi, 0, cam(papiSide + 0.001, 1000, switchZ), true) == nil, 'Outside the PAPI sector is dark.')
T.check(colour(papi, 0, cam(0, -1000, switchZ), true) == nil, 'Behind PAPI is dark.')
T.check(colour(papi, 0, cam(0, 0, switchZ), true) == nil, 'Directly above PAPI has no approach azimuth.')
T.check(colour(papi, 0, cam(0, 8000, 10000), false) == 'white'
  and colour(papi, 0, cam(0, 8000.01, 10000), false) == nil, 'PAPI has an 8 km horizontal range.')
front.fx, front.fy = 0, 1
T.check(colour(papi, 0, front, false) == 'red', 'PAPI does not use the direction the camera points.')

local function reilPair(system, y, yaw, x)
  x = x or 0
  return { row('reil', 0, system .. ':0', system, x - 5, y, 0, yaw),
           row('reil', 0, system .. ':1', system, x + 5, y, 0, yaw) }
end
local pair = reilPair('rw:le:reil', 0)
for _, sample in ipairs({ { 0.01, 'white' }, { 0.10 }, { 0.51, 'white' }, { 0.067 }, { 0.5, 'white' }, { 2.567 } }) do
  T.check(colour(pair[1], sample[1], front, false) == sample[2]
    and colour(pair[2], sample[1], front, true) == sample[2], 'REIL pair shares its phase by day and night at ' .. sample[1])
end
local reil = row('reil', 0)
local approachSide = 1000 * math.tan(math.rad(30))
T.check(colour(reil, 0.01, cam(approachSide, 1000, 0), false) == 'white'
    and colour(reil, 0.01, cam(-approachSide - 0.001, 1000, 0), false) == nil
    and colour(reil, 0.01, back, false) == nil, 'REIL uses a strict forward 30-degree sector.')
T.check(colour(reil, 0.01, cam(0, 8000, 0), false) == 'white'
  and colour(reil, 0.01, cam(0, 8000.01, 0), false) == nil, 'REIL has an 8 km draw cutoff.')
local outer, nextSlot, lastSlot = row('approach', 0), row('approach', 1), row('approach', 19)
for _, sample in ipairs({ { 0.01, 'white' }, { 0.03, nil, 'white' }, { 0.49 }, { 0.51, 'white' },
    { 0.020, nil, 'white' }, { 0.40 } }) do
  T.check(colour(outer, sample[1], front, false) == sample[2] and colour(nextSlot, sample[1], front, true) == sample[3],
    'Approach sequence uses separate 20 ms slots at ' .. sample[1])
end
T.check(colour(lastSlot, 0.38, front, false) == 'white' and colour(lastSlot, 0.39999, front, true) == 'white'
  and colour(lastSlot, 0.4, front, true) == nil, 'The last approach pulse ends at 400 ms.')
T.check(colour(outer, 0.01, cam(approachSide + 0.001, 1000, 0), true) == nil
  and colour(outer, 0.01, cam(0, 8000.01, 0), true) == nil, 'Approach flashers have a sector and a draw cutoff.')

local guard0, guard1 = row('guard', 0), row('guard', 1)
for _, sample in ipairs({ { 0, 'yellow' }, { 0.62499, 'yellow' }, { 0.625, nil, 'yellow' }, { 1.25, 'yellow' },
    { 1.875, nil, 'yellow' }, { 2.5, 'yellow' } }) do
  T.check(colour(guard0, sample[1], front, true) == sample[2] and colour(guard1, sample[1], front, false) == sample[3],
    'Guard phases are alternating and independent of daylight at ' .. sample[1])
end
local left = row('guard', 0, nil, nil, 0, 0, 0, 90)
T.check(colour(left, 0, cam(-750, 0, 0), false) == 'yellow'
  and colour(left, 0, cam(-750.01, 0, 0), false) == nil
  and colour(left, 0, cam(0, 10, 0), false) == nil
  and colour(left, 0, cam(10, 0, 0), false) == nil, 'Guard lights use the forward hemisphere and 750 m cutoff.')

local threshold, runwayEnd = row('threshold', 0), row('end', 0, nil, nil, 0, 0, 0, 180)
local edge = row('edge', { 'yellow', 'white' })
local centre = row('centre', { 'red', 'white' }, nil, nil, 0, 0, 0, 90)
for _, time in ipairs({ 0.01, 0.20, 0.49, 0.51, 0.625, 1.25 }) do
  T.check(colour(threshold, time, front, true) == 'green' and colour(threshold, time, back, true) == nil,
    'The green threshold is steady and faces the approach.')
  T.check(colour(runwayEnd, time, back, true) == 'red' and colour(runwayEnd, time, front, true) == nil,
    'The red runway end is steady and faces the runway.')
  T.check(colour(edge, time, front, true) == 'yellow' and colour(edge, time, back, true) == 'white',
    'Caution edge lights are steady and change colour only with the viewing side.')
  T.check(colour(centre, time, cam(-100, 0, 0), true) == 'red'
    and colour(centre, time, cam(100, 0, 0), true) == 'white'
    and colour(centre, time, front, true) == 'white', 'Centreline colours use the positive facing dot product.')
end
for _, steady in ipairs({ threshold, runwayEnd, edge, centre }) do
  T.check(colour(steady, 0.01, front, false) == nil and colour(steady, 0.01, back, false) == nil,
    'Directional steady fixtures are dark by day.')
end
T.check(colour(edge, 0, cam(0, 8000, 0), true) == 'yellow'
  and colour(edge, 0, cam(0, 8000.01, 0), true) == nil, 'Steady fixtures have the 8 km draw cutoff.')

local function badField(index, value)
  local r = row('papi', 3.5)
  r[index] = value
  return r
end
local bad = {
  false, {}, { 0, 0, 0, 0, 0, 1, 1, 0 }, row('unknown', 0),
  row('edge', { 'blue', 'white' }), row('centre', { 'red' }), row('edge', 'white'),
  row('guard', 2), row('approach', 0.5), row('approach', 20), row('reil', 1), row('end', false),
  badField(1, 'lampglow'), badField(1, -1), badField(2, 0 / 0), badField(3, '0'), badField(4, math.huge),
  badField(5, nil), badField(6, 2), badField(7, 0), badField(8, 1), badField(10, 90), badField(10, '3.5'),
  badField(11, ''), badField(12, nil),
}
T.check(rig.validRow(papi) and rig.validRow(row('reil', 0, nil, nil, 0, 0, 0, 0, 0)),
  'Validation accepts both a named group and a zero-based group index.')
for index, r in ipairs(bad) do
  T.check(not rig.validRow(r) and colour(r, 0, front, true) == nil, 'Malformed row ' .. index .. ' cannot show.')
end

-- The runtime tests stub only the scene API. Positions, timing, selection, and pooling use the real module.
local S = dofile(dir .. '/stubs.lua')
local shapeRoot = '/levels/beamng_earth/art/shapes/beamngEarth/bne_aflsig_'
local function lensAt(x, y, c)
  for _, o in pairs(S.objects) do
    if o.class == 'TSStatic' and not o.hidden and o.pos.x == x and o.pos.y == y
      and (not c or o.fields.shapeName == shapeRoot .. c .. '.dae') then return o.id end
  end
end
local function shown()
  local n = 0
  for _, o in pairs(S.objects) do
    if o.class == 'TSStatic' and not o.hidden then n = n + 1 end
  end
  return n
end

rig.onRows('bad', bad, true)
rig.update(0.1, front, true)
T.check(#S.liveOf('TSStatic') == 0, 'Malformed signal rows do not become steady scene objects.')
rig.onRows('far:left', { pair[1] }, false)
rig.update(0.41, front, false)
T.check(shown() == 0, 'An incomplete REIL pair stays dark during a pulse.')
rig.onRows('far:right', { pair[2] }, false)
rig.update(0, front, false)
local oldLeft, oldRight = lensAt(-5, 0, 'white'), lensAt(5, 0, 'white')
T.check(shown() == 2 and oldLeft and oldRight, 'A pair split between keys shows together in the shared phase.')
local near = reilPair('rw:le:reil', 0, 0, 2)
rig.onRows('near', near, true)
rig.update(0, front, false)
T.check(shown() == 2 and lensAt(-3, 0) == oldLeft and lensAt(7, 0) == oldRight,
  'Near data wins over far data without changing lens object IDs.')
rig.onRows('near', {}, true)
rig.update(0, front, false)
T.check(shown() == 2 and lensAt(-5, 0) == oldLeft and lensAt(5, 0) == oldRight,
  'An empty near replacement returns both fixtures to their far positions.')
local shifted = reilPair('rw:le:reil', 700, 90, 500)
rig.onRows('far:left', { shifted[1] }, false)
rig.onRows('far:right', { shifted[2] }, false)
local shiftedCam = cam(400, 700, 0)
rig.update(0, shiftedCam, false)
T.check(shown() == 2 and lensAt(495, 700) == oldLeft and lensAt(505, 700) == oldRight,
  'Rebase uses new positions and yaw without resetting the clock or recreating the lenses.')
rig.update(0.06, shiftedCam, false)
T.check(shown() == 0, 'The same REIL pulse ends after the rebase.')
rig.dropKey('far:left')
rig.update(0.44, shiftedCam, false)
T.check(shown() == 0, 'Dropping one key hides the incomplete REIL installation on the next pulse.')
rig.onRows('far:left', { shifted[1] }, false)
rig.update(0, shiftedCam, false)
T.check(shown() == 2, 'Reloading a key joins the current pulse.')
rig.update(0, nil, false)
T.check(shown() == 0, 'The rig hides all lenses without a camera.')
rig.reset()

local chase = {}
for slot = 0, 19 do
  chase[#chase + 1] = row('approach', slot, 'le:' .. slot, 'le', slot, -100, 0, 0)
  chase[#chase + 1] = row('approach', slot, 'he:' .. slot, 'he', slot, 100, 0, 180)
end
rig.onRows('chase', chase, false)
local origin = cam(0, 0, 0)
local function onlySlot(slot)
  if slot == nil then return shown() == 0 end
  return shown() == 2 and lensAt(slot, -100, 'white') and lensAt(slot, 100, 'white')
end
rig.update(0.37, origin, false)
T.check(onlySlot(18), 'Both approaches show the current slot, not earlier skipped slots.')
rig.update(0.08, origin, false)
T.check(onlySlot(19), 'A slow frame that skips pulse intervals shows only the latest complete slot.')
rig.update(0, origin, false)
T.check(onlySlot(nil), 'The catch-up pulse cannot persist on another frame.')
rig.update(0.03, origin, true)
T.check(onlySlot(nil), 'A dark interval stays dark if this frame skipped no pulse.')
rig.update(0.03, origin, true)
T.check(onlySlot(0), 'The approach chase starts again at the outermost slot.')
rig.update(0.02, origin, true)
T.check(onlySlot(1), 'The next station can light before the 5 Hz selection refresh.')
rig.update(10.42, origin, true)
T.check(onlySlot(19), 'A multi-cycle hitch shows only the latest crossed slot on both approaches.')
rig.update(0.01, origin, true)
T.check(onlySlot(nil), 'A multi-cycle catch-up also lasts only one frame.')
rig.reset()

local dense = {}
local function edgeAt(i, x)
  return row('edge', { 'white', 'yellow' }, string.format('edge:%04d', i), 'edge', x, 0, 0, 0, 1)
end
for i = 1, 800 do dense[i] = edgeAt(i, i) end
dense[#dense + 1] = edgeAt(0, -506)
local bar = {}
for i, angle in ipairs(angles) do
  bar[i] = row('papi', angle, 'papi:' .. i, 'papi', 9 * i, -1500)
end
rig.onRows('dense', dense, true)
rig.onRows('bar:first', { bar[1], bar[2], bar[3] }, false)
rig.onRows('pair', reilPair('pair', -2500), false)
local nearCam = cam(0, 1, 0)
rig.update(0, nearCam, true)
T.check(shown() == 512 and not lensAt(9, -1500), 'The cap excludes a streamed but incomplete PAPI bar.')
rig.onRows('bar:rest', { bar[4] }, true)
rig.update(0, nearCam, true)
for i = 1, #bar do T.check(lensAt(9 * i, -1500, 'red'), 'PAPI lenses take priority over nearer single fixtures.') end
T.check(shown() == 512 and lensAt(-5, -2500, 'white') and lensAt(5, -2500, 'white'),
  'A complete REIL pair also takes priority without exceeding the lens cap.')
T.check(lensAt(-506, 0) and not lensAt(506, 0) and not lensAt(507, 0),
  'The nearest remaining singles win, with stable IDs breaking an equal-distance tie.')
rig.reset()

rig.onRows('dense', dense, true)
rig.update(0, nearCam, true)
local white = lensAt(1, 0, 'white')
T.check(white and shown() == 512 and #S.liveOf('TSStatic') == 512, 'A dense list has at most 512 selected lenses.')
local reverseCam = cam(0, -1, 0)
rig.update(0.04, reverseCam, true)
local yellow = lensAt(1, 0, 'yellow')
T.check(yellow and shown() == 512 and #S.liveOf('TSStatic') == 1024,
  'Two colours per selected lens fit within the 1024-object pool.')
rig.update(0, nearCam, true)
T.check(lensAt(1, 0, 'white') == white and shown() == 512, 'A visible colour reuses its object after a colour switch.')
rig.update(0, reverseCam, true)
T.check(lensAt(1, 0, 'yellow') == yellow, 'The second colour also keeps its object.')
local moved = cam(800, 1, 0)
rig.update(0.159, moved, true)
T.check(lensAt(1, 0) and not lensAt(800, 0), 'Camera movement does not rescan the candidates before 200 ms.')
rig.update(0.001, moved, true)
T.check(not lensAt(1, 0) and lensAt(800, 0) and shown() == 512, 'At 200 ms, the newest nearest selection hides the old lenses.')
local newColour = {}
for i = 1, #dense do newColour[i] = row('centre', { 'red', 'white' }, 'new:' .. i, 'centre', i, 0) end
rig.onRows('dense', newColour, true)
rig.update(0, moved, true)
T.check(lensAt(800, 0, 'red') and shown() == 512 and #S.liveOf('TSStatic') == 1024,
  'A replacement can reclaim unused objects of other colours at the pool cap.')
local validObjects = not S.calls.createObject_PointLight and not S.calls.reloadCollision
for _, o in ipairs(S.liveOf('TSStatic')) do
  validObjects = validObjects and o.fieldsAtRegister.collisionType == 'None' and o.fieldsAtRegister.decalType == 'None'
    and o.fields.shapeName:sub(1, #shapeRoot) == shapeRoot and not o.canSave
end
T.check(validObjects, 'Every lens uses the signal shape directory, has no collision, and creates no PointLight.')
rig.onRows('dense', {}, true)
rig.update(0, moved, true)
T.check(shown() == 0, 'An empty replacement hides the entire old selection.')
rig.reset()
T.check(#S.liveOf('TSStatic') == 0 and #S.liveOf('SimGroup') == 0, 'Reset deletes active and unused scene objects.')

rig.onRows('dense', dense, true)
local guards = {}
for side = 0, 1 do
  for phase = 0, 1 do
    guards[#guards + 1] = row('guard', phase, 'guard:' .. side .. ':' .. phase, 'guard', side * 10 + phase * 1.5, -650)
  end
end
rig.onRows('guard', guards, false)
rig.update(0, nearCam, false)
T.check(shown() == 2 and lensAt(0, -650, 'yellow') and lensAt(10, -650, 'yellow'),
  'Daylight guard signals are not crowded out by closer, night-only fixtures.')
rig.update(0.625, nearCam, false)
T.check(shown() == 2 and lensAt(1.5, -650, 'yellow') and lensAt(11.5, -650, 'yellow'),
  'Both sides switch phases together, with only one lens lit per pair.')
rig.reset()
T.done('test_airfieldsignals')
