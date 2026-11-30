local M = {}

local SHAPES = '/levels/beamng_earth/art/shapes/beamngEarth/'
local GROUP = 'bngEarthAirfieldSignals'
local COLOURS = { 'white', 'red', 'yellow', 'green' }
local colourKnown, shape = {}, {}
for _, colour in ipairs(COLOURS) do
  colourKnown[colour] = true
  shape[colour] = SHAPES .. 'bne_aflsig_' .. colour .. '.dae'
end
local namedGroup = { afl_blue = true }
for _, colour in ipairs(COLOURS) do namedGroup['afl_' .. colour] = true end

local RUNWAY_RANGE2 = 8000 ^ 2
local APPROACH_CONE = math.tan(math.rad(30))
local SIGNALS = {
  papi = { count = 4, cone = math.tan(math.rad(10)), horizontal = true },
  reil = { count = 2, cone = APPROACH_CONE },
  approach = { cone = APPROACH_CONE },
  guard = { front = true, range2 = 750 ^ 2 },
  threshold = { front = true, steady = true },
  ['end'] = { front = true, steady = true },
  edge = { steady = true },
  centre = { steady = true },
}
local MAX_LENSES, MAX_OBJECTS = 512, 1024
local REFRESH_MS = 200
local CHASE_PERIOD_MS, CHASE_STEP_MS, CHASE_COUNT = 500, 20, 20
local REIL_ON_MS, GUARD_STEP_MS, CLOCK_MS = 67, 625, 2500

local function finite(n)
  return type(n) == 'number' and n > -math.huge and n < math.huge
end

local function nonempty(s)
  return type(s) == 'string' and s ~= ''
end

-- Dynamic rows use the placed furniture layout, with four signal fields appended.
function M.validRow(row)
  if type(row) ~= 'table' then return false end
  local group, signal, arg = row[1], row[9], row[10]
  if not SIGNALS[signal] or not (namedGroup[group] or (finite(group) and group >= 0 and group % 1 == 0))
    or not (finite(row[2]) and finite(row[3]) and finite(row[4]) and finite(row[5]))
    or row[6] ~= 1 or row[7] ~= 1 or row[8] ~= 0
    or not nonempty(row[11]) or not nonempty(row[12]) then return false end
  if signal == 'papi' then return finite(arg) and arg > 0 and arg < 90 end
  if signal == 'approach' then return finite(arg) and arg >= 0 and arg < CHASE_COUNT and arg % 1 == 0 end
  if signal == 'guard' then return arg == 0 or arg == 1 end
  if signal == 'edge' or signal == 'centre' then
    return type(arg) == 'table' and colourKnown[arg[1]] == true and colourKnown[arg[2]] == true and arg[3] == nil
  end
  return arg == 0
end

local function fixture(row)
  local kind, arg, yaw = row[9], row[10], row[5] % 360
  local theta = math.rad(yaw)
  local fx, fy = -math.sin(theta), math.cos(theta) -- Counterclockwise from +Y.
  if yaw % 90 == 0 then fx, fy = math.floor(fx + 0.5), math.floor(fy + 0.5) end
  local c1, c2, slope = 'white'
  if kind == 'papi' then
    c1, c2, slope = 'red', 'white', math.tan(math.rad(arg))
  elseif kind == 'guard' then
    c1 = 'yellow'
  elseif kind == 'threshold' then
    c1 = 'green'
  elseif kind == 'end' then
    c1 = 'red'
  elseif kind == 'edge' or kind == 'centre' then
    c1, c2 = arg[1], arg[2]
  end
  return { id = row[11], system = row[12], x = row[2], y = row[3], z = row[4], fx = fx, fy = fy,
    kind = kind, spec = SIGNALS[kind], arg = arg, c1 = c1, c2 = c2, slope = slope }
end

local function validCamera(camera)
  return type(camera) == 'table' and finite(camera.x) and finite(camera.y) and finite(camera.z)
end

local function view(f, camera)
  local dx, dy, dz = camera.x - f.x, camera.y - f.y, camera.z - f.z
  local horizontal2 = dx * dx + dy * dy
  local distance2 = horizontal2 + dz * dz
  local spec = f.spec
  if (spec.horizontal and horizontal2 or distance2) > (spec.range2 or RUNWAY_RANGE2) then return nil end
  local front = dx * f.fx + dy * f.fy
  if spec.cone then
    if front <= 0 or math.abs(dx * f.fy - dy * f.fx) > front * spec.cone then return nil end
  elseif spec.front and front <= 0 then
    return nil
  end
  return distance2, front, horizontal2
end

-- All signals repeat together after 2.5 seconds. Milliseconds keep pulse boundaries in one unit.
local function wrappedMs(seconds)
  local ms = seconds * 1000
  if ms == math.huge then return (seconds % (CLOCK_MS / 1000)) * 1000, ms end
  return ms % CLOCK_MS, ms
end

local function phases(ms, stepMs)
  local phase = ms % CHASE_PERIOD_MS
  local slot = math.floor(phase / CHASE_STEP_MS)
  if slot >= CHASE_COUNT then
    local lastStart = (CHASE_COUNT - 1) * CHASE_STEP_MS
    -- This frame skipped the whole last pulse. Use only that slot, and only for this frame.
    slot = stepMs > phase - lastStart and CHASE_COUNT - 1 or nil
  end
  return slot, phase < REIL_ON_MS, math.floor(ms / GUARD_STEP_MS) % 2
end

local function colourAt(f, camera, night, slot, reil, guard)
  if f.spec.steady and not night then return nil end
  local distance2, front, horizontal2 = view(f, camera)
  if not distance2 then return nil end
  if f.kind == 'papi' then
    -- Compare elevation to the switch angle without rounding the angle of the camera.
    return camera.z >= f.z + math.sqrt(horizontal2) * f.slope and f.c2 or f.c1
  end
  if f.kind == 'approach' and f.arg ~= slot or f.kind == 'reil' and not reil
    or f.kind == 'guard' and f.arg ~= guard then return nil end
  return front <= 0 and f.c2 or f.c1
end

function M.appearance(row, elapsedSeconds, camera, night)
  if not M.validRow(row) or not finite(elapsedSeconds) or elapsedSeconds < 0 or not validCamera(camera) then return nil end
  local slot, reil, guard = phases(wrappedMs(elapsedSeconds), 0)
  return colourAt(fixture(row), camera, night, slot, reil, guard)
end

local sources, candidates, selected, byId = {}, {}, {}, {}
local dirty, elapsedMs, remainingMs = false, 0, 0
local free, pooled, materialsReady = {}, 0, false
for _, colour in ipairs(COLOURS) do free[colour] = {} end

function M.onRows(key, rows, near)
  if type(key) ~= 'string' then return end
  local fixtures
  if type(rows) == 'table' then
    for _, row in ipairs(rows) do
      if M.validRow(row) then
        local f = fixture(row)
        f.key, f.near = key, near == true
        fixtures = fixtures or {}
        fixtures[#fixtures + 1] = f
      end
    end
  end
  if fixtures or sources[key] then
    sources[key], dirty = fixtures, true
  end
end

function M.dropKey(key)
  if sources[key] then sources[key], dirty = nil, true end
end

local function idOrder(a, b) return a.id < b.id end

local function rebuildCandidates()
  local unique, groups = {}, { papi = {}, reil = {} }
  for _, rows in pairs(sources) do
    for _, f in ipairs(rows) do
      local prev = unique[f.id]
      if not prev or (f.near and not prev.near) or (f.near == prev.near and f.key < prev.key) then unique[f.id] = f end
    end
  end
  candidates = {}
  for _, f in pairs(unique) do
    if f.spec.count then
      local systems = groups[f.kind]
      local installation = systems[f.system]
      if not installation then
        installation = { id = f.system, rows = {} }
        systems[f.system] = installation
      end
      local members = installation.rows
      members[#members + 1] = f
    else
      candidates[#candidates + 1] = f
    end
  end
  for kind, systems in pairs(groups) do
    for _, installation in pairs(systems) do
      if #installation.rows == SIGNALS[kind].count then
        table.sort(installation.rows, idOrder)
        candidates[#candidates + 1] = installation
      end
    end
  end
end

local function nearer(a, b)
  return a.distance2 < b.distance2 or (a.distance2 == b.distance2 and a.id < b.id)
end

-- Each heap keeps only the nearest candidates of one size, with the farthest at its root.
local function retain(heap, c, limit)
  local n = #heap
  if n < limit then
    local i = n + 1
    while i > 1 do
      local parent = math.floor(i / 2)
      if not nearer(heap[parent], c) then break end
      heap[i], i = heap[parent], parent
    end
    heap[i] = c
  elseif nearer(c, heap[1]) then
    local i = 1
    while i * 2 <= n do
      local child = i * 2
      if child < n and nearer(heap[child], heap[child + 1]) then child = child + 1 end
      if not nearer(c, heap[child]) then break end
      heap[i], i = heap[child], child
    end
    heap[i] = c
  end
end

local function hide(lens)
  if not lens.lit then return end
  local o = scenetree.findObjectById(lens[lens.lit].id)
  if o then o:setHidden(true) end
  lens.lit = nil
end

local function release(lens, colour)
  local slot = lens[colour]
  if not slot then return end
  if lens.lit == colour then hide(lens) end
  local stack = free[colour]
  stack[#stack + 1], lens[colour] = slot, nil
end

local function selectLenses(camera, night)
  if dirty then rebuildCandidates() end
  local single, pairs2, bars = {}, {}, {}
  local heaps = { [1] = single, [2] = pairs2, [4] = bars }
  for _, c in ipairs(candidates) do
    local distance2, count
    if c.rows then
      count = #c.rows
      for _, member in ipairs(c.rows) do
        local d2 = view(member, camera)
        if d2 and (not distance2 or d2 < distance2) then distance2 = d2 end
      end
    elseif night or not c.spec.steady then
      distance2, count = view(c, camera), 1
    end
    if distance2 then
      c.distance2 = distance2
      retain(heaps[count], c, MAX_LENSES / count)
    end
  end
  table.sort(single, nearer)
  table.sort(pairs2, nearer)
  table.sort(bars, nearer)

  local nextSelected, nextById = {}, {}
  local function selectOne(f)
    local lens = byId[f.id]
    if not lens then
      lens = { row = f }
    elseif lens.row ~= f then
      for _, colour in ipairs(COLOURS) do
        if colour ~= f.c1 and colour ~= f.c2 then release(lens, colour) end
      end
      lens.row = f
    end
    nextSelected[#nextSelected + 1], nextById[f.id] = lens, lens
  end
  -- Do not divide an installation to fill the last slots. A pair can fit where a bar cannot.
  local p, b = 1, 1
  while #nextSelected + 2 <= MAX_LENSES do
    local pair, bar = pairs2[p], #nextSelected + 4 <= MAX_LENSES and bars[b] or nil
    if not (pair or bar) then break end
    local installation
    if bar and (not pair or nearer(bar, pair)) then
      installation, b = bar, b + 1
    else
      installation, p = pair, p + 1
    end
    for _, f in ipairs(installation.rows) do selectOne(f) end
  end
  for i = 1, math.min(#single, MAX_LENSES - #nextSelected) do selectOne(single[i]) end
  for _, lens in ipairs(selected) do
    if not nextById[lens.row.id] then
      for _, colour in ipairs(COLOURS) do release(lens, colour) end
    end
  end
  selected, byId, dirty, remainingMs = nextSelected, nextById, false, REFRESH_MS
end

local function clearScene()
  local g = scenetree and scenetree.findObject(GROUP)
  if g then g:deleteAllObjects(); g:delete() end
end

local function spawn(colour)
  if not scenetree or not scenetree.MissionGroup then return nil end
  local g = scenetree.findObject(GROUP)
  if not g then
    g = createObject('SimGroup')
    g.canSave = false
    g:registerObject(GROUP)
    scenetree.MissionGroup:addObject(g)
  end
  if not materialsReady then
    if loadJsonMaterialsFile and not scenetree.findObject('bne_aflsig_white0') then
      loadJsonMaterialsFile(SHAPES .. 'airfield_lights.materials.json')
    end
    materialsReady = true
  end
  local o = createObject('TSStatic')
  o:setField('shapeName', 0, shape[colour])
  o:setField('collisionType', 0, 'None')
  o:setField('decalType', 0, 'None')
  o:setField('castShadows', 0, 'false')
  o:setField('dynamic', 0, 'true')
  o.canSave = false
  o:setHidden(true)
  o:registerObject('')
  g:addObject(o)
  pooled = pooled + 1
  return { id = o:getID() }, o
end

local function acquire(colour)
  local stack = free[colour]
  while #stack > 0 do
    local slot = table.remove(stack)
    local o = scenetree.findObjectById(slot.id)
    if o then return slot, o end
    pooled = pooled - 1
  end
  if pooled >= MAX_OBJECTS then
    for _, spare in ipairs(COLOURS) do
      local slot = table.remove(free[spare])
      if slot then
        local o = scenetree.findObjectById(slot.id)
        if o then o:delete() end
        pooled = pooled - 1
        break
      end
    end
  end
  if pooled < MAX_OBJECTS then return spawn(colour) end
end

local function show(lens, colour)
  if lens.lit ~= colour then hide(lens) end
  if not colour then return end
  local f, slot = lens.row, lens[colour]
  if slot and lens.lit and slot.x == f.x and slot.y == f.y and slot.z == f.z then return end
  local o = slot and scenetree.findObjectById(slot.id)
  if not o then
    if slot then pooled = pooled - 1 end
    slot, o = acquire(colour)
    lens[colour], lens.lit = slot, nil
    if not slot then return end
  end
  if slot.x ~= f.x or slot.y ~= f.y or slot.z ~= f.z then
    o:setPosition(vec3(f.x, f.y, f.z))
    slot.x, slot.y, slot.z = f.x, f.y, f.z
  end
  if not lens.lit then o:setHidden(false); lens.lit = colour end
end

function M.update(dtReal, camera, night)
  local advance, stepMs = wrappedMs(finite(dtReal) and math.max(dtReal, 0) or 0)
  elapsedMs = (elapsedMs + advance) % CLOCK_MS
  remainingMs = remainingMs - stepMs
  if not validCamera(camera) then
    for _, lens in ipairs(selected) do hide(lens) end
    remainingMs = 0
    return
  end
  if dirty or remainingMs <= 0 then selectLenses(camera, night) end
  local slot, reil, guard = phases(elapsedMs, stepMs)
  for _, lens in ipairs(selected) do
    show(lens, colourAt(lens.row, camera, night, slot, reil, guard))
  end
end

function M.reset()
  clearScene()
  sources, candidates, selected, byId = {}, {}, {}, {}
  dirty, elapsedMs, remainingMs, pooled, materialsReady = false, 0, 0, 0, false
  for _, colour in ipairs(COLOURS) do free[colour] = {} end
end

clearScene() -- A Lua VM reload does not unload the old extension.
return M
