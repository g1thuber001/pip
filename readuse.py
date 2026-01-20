from read_new1 import read_cdb, DOF6

m = read_cdb("PIPE288_PLAST.cdb")

print("=" * 80)
print("Basic")
print("num nodes     :", len(m.nodes))
print("num elements  :", len(m.elements))
print("num materials :", len(m.materials))
print("num sections  :", len(m.sections))

print("\n" + "=" * 80)
print("Surface loads (raw SFE list)")
print("num surface_loads:", len(m.surface_loads))
if m.surface_loads:
    print("first surface_load:", m.surface_loads[0])

# 统计 PRES 数量
pres = [sl for sl in m.surface_loads if sl.label.upper() == "PRES"]
print("num PRES surface_loads:", len(pres))
if pres:
    # 打印前 5 个 PRES
    for sl in pres[:5]:
        print(f"  PRES: elem={sl.elem_id}, face={sl.face}, kcn={sl.kcn}, values={sl.values}, pressure={sl.pressure}")

print("\npressure_loads (compact map: elem->face->p)")
print("num elements in pressure_loads:", len(m.pressure_loads))
print("pressure_loads keys (first 10):", list(m.pressure_loads.keys())[:10])
# 打印前 5 个元素的 pressure faces
k = 0
for eid in sorted(m.pressure_loads.keys()):
    print(f"  elem {eid}: faces={m.pressure_loads[eid]}")
    k += 1
    if k >= 5:
        break

# 一致性检查：pressure_loads 里的 (eid,face) 是否都能在 surface_loads 里找到 PRES
pres_pairs = {(int(sl.elem_id), int(sl.face)) for sl in pres}
missing_pairs = []
for eid, faces in m.pressure_loads.items():
    for face in faces.keys():
        if (int(eid), int(face)) not in pres_pairs:
            missing_pairs.append((int(eid), int(face)))

print("pressure_loads pairs missing in surface_loads(PRES):", missing_pairs[:20],
      ("...(total %d)" % len(missing_pairs) if len(missing_pairs) > 20 else ""))

print("\n" + "=" * 80)
print("Boundary conditions (D)")
print("num constrained nodes:", len(m.bcs))
if m.bcs:
    # 打印前 10 个约束节点
    for nid in list(sorted(m.bcs.keys()))[:10]:
        bc = m.bcs[nid]
        # 按 DOF6 顺序显示
        items = [(dof, bc[dof]) for dof in DOF6 if dof in bc]
        if not items:
            # 也可能是别的 key
            items = sorted(bc.items())
        print(f"  node {nid}: {items}")

    # 统计每个 DOF 被约束的次数
    dof_count = {d: 0 for d in DOF6}
    other_keys = {}
    for bc in m.bcs.values():
        for k in bc.keys():
            ku = k.upper()
            if ku in dof_count:
                dof_count[ku] += 1
            else:
                other_keys[ku] = other_keys.get(ku, 0) + 1
    print("BC dof counts:", dof_count)
    if other_keys:
        print("BC other keys:", other_keys)

print("\n" + "=" * 80)
print("Nodal loads (F)")
print("num loaded nodes:", len(m.nodal_loads))
if m.nodal_loads:
    # 统计合力/合矩（按常见分量）
    comps = ["FX", "FY", "FZ", "MX", "MY", "MZ"]
    total = {c: 0.0 for c in comps}
    other = {}

    for nid, ld in m.nodal_loads.items():
        for k, v in ld.items():
            ku = k.upper()
            if ku in total:
                total[ku] += float(v)
            else:
                other[ku] = other.get(ku, 0.0) + float(v)

    print("Total nodal loads sum:", total)
    if other:
        print("Other load components sum:", other)

    # 打印前 10 个结点力
    for nid in list(sorted(m.nodal_loads.keys()))[:10]:
        print(f"  node {nid}: {m.nodal_loads[nid]}")

print("\n" + "=" * 80)
print("Quick sanity checks")
# 1) 元素使用的材料是否缺失
elem_mats = sorted({e.mat_id for e in m.elements.values()})
bad_mat_ids = [mid for mid in elem_mats if mid not in m.materials]
print("mat_id used by elements but not found in materials:", bad_mat_ids)

# 2) 面力施加到的 elem 是否存在
bad_pres_eids = [sl.elem_id for sl in pres if sl.elem_id not in m.elements]
print("PRES refers to missing elements:", bad_pres_eids[:20],
      ("...(total %d)" % len(bad_pres_eids) if len(bad_pres_eids) > 20 else ""))

# 3) 约束/载荷节点是否存在
bad_bc_nodes = [nid for nid in m.bcs.keys() if nid not in m.nodes]
bad_f_nodes = [nid for nid in m.nodal_loads.keys() if nid not in m.nodes]
print("PRES refers to missing elements:", bad_pres_eids[:20],
      ("...(total %d)" % len(bad_pres_eids) if len(bad_pres_eids) > 20 else ""))

print("BC refers to missing nodes:", bad_bc_nodes[:20],
      ("...(total %d)" % len(bad_bc_nodes) if len(bad_bc_nodes) > 20 else ""))

print("F refers to missing nodes:", bad_f_nodes[:20],
      ("...(total %d)" % len(bad_f_nodes) if len(bad_f_nodes) > 20 else ""))

