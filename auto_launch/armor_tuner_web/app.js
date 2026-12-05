"use strict";

const $ = (id) => document.getElementById(id);
const groupLabels = {
  all: "全部参数",
  preprocess: "ROI 与预处理",
  inference: "模型与推理",
  postprocess: "检测后处理",
  tracking: "目标跟踪",
  selection: "目标选择",
  prediction: "下游预测与保护",
  processing: "运行性能",
  other: "其他参数",
};
const parameterSections = [
  {group: "preprocess", label: "识别范围与全画面回退", pattern: /^armor\.roi\./},
  {group: "inference", label: "模型选择与设备", pattern: /^armor\.inference\.(model|device)$/},
  {group: "inference", label: "0526 模型配置", model: "0526", pattern: /^armor\.inference\.models\.0526\./},
  {group: "inference", label: "0726 模型配置", model: "0726", pattern: /^armor\.inference\.models\.0726\./},
  {group: "inference", label: "模型文件、输入尺寸与批量上限", pattern: /^armor\.inference\.(resolution\.|model_path$|max_batch$)/},
  {group: "inference", label: "进程间通信", pattern: /^armor\.inference\.shm_key$/},
  {group: "postprocess", label: "初始目标颜色", pattern: /^mcu_telemetry\.color\.initial$/},
  {group: "postprocess", label: "类别忽略与映射", pattern: /^armor\.inference\.class_handling\./},
  {group: "tracking", targets: ["robot"], label: "普通机器人 · 建立跟踪与失检", pattern: /^armor\.super_power_ekf\.(observation_lost_timeout_sec|min_detect_count|max_temp_lost_count)$/},
  {group: "tracking", targets: ["robot"], label: "普通机器人 · 几何模型与帧间隔", pattern: /^armor\.super_power_ekf\.(initial_radius_m|max_dt_s|armor_num)$/},
  {group: "tracking", targets: ["robot"], label: "普通机器人 · 角速度估计", pattern: /^armor\.super_power_ekf\.angular_velocity_fit\./},
  {group: "tracking", targets: ["robot"], label: "普通机器人 · 双板联合观测", pattern: /^armor\.super_power_ekf\.joint_update[_.]/},
  {group: "tracking", targets: ["outpost", "base"], label: "前哨站与基地共用 · 失检复位", pattern: /^armor\.observation_lost_timeout$/},
  {group: "tracking", targets: ["outpost"], label: "前哨站 · 初始化", pattern: /^armor\.outpost_esekf\.init_/},
  {group: "tracking", targets: ["outpost"], label: "前哨站 · 装甲板高度差", pattern: /^armor\.outpost_esekf\.dz_/},
  {group: "tracking", targets: ["outpost"], label: "前哨站 · 过程与观测噪声", pattern: /^armor\.outpost_esekf\./},
  {group: "selection", label: "跨帧目标切换", pattern: /^armor\.target_selection\.stage5_stick_priority_m$/},
  {group: "prediction", label: "预测使用的转速分档", pattern: /^armor\.target_selection\.(slow|fast)_angular_velocity_/},
  {group: "prediction", label: "输出保护 · 真实观测时效", pattern: /^armor\.fire_observation_timeout$/},
  {group: "processing", label: "队列容量", pattern: /^armor\.pipeline\.queue_max_sizes$/},
  {group: "processing", label: "流水线各阶段批量", pattern: /^armor\.pipeline\./},
  {group: "other", label: "其他参数", pattern: /./},
];
const parameterDescriptions = {
  "armor.roi": {
    enabled: "开启自适应识别范围，按当前检测和跟踪状态选择全画面或局部区域。",
    target_span_m: "已锁定目标时，用于计算裁剪区域大小的实际覆盖边长。",
    monitor_interval: "使用局部区域时，每隔多少帧额外识别一次全画面。",
    full_frame_hold_s: "在局部区域边缘或外侧发现目标后，全画面识别至少保持多久。",
    scan_interval: "没有目标时，每隔多少帧额外识别一个画面分块。",
    tile_overlap_px: "分块扫描时，相邻分块至少重叠的像素数。",
    bbox_expand_factor: "有检测结果但尚未锁定时，裁剪区域相对检测包围框的放大倍数。",
    boundary_margin_px: "用于判断检测框是否靠近局部区域边缘的内缩距离。",
  },
  "armor.inference": {
    model: "选择推理和后处理使用的模型版本，并读取该版本对应的配置。",
    device: "运行推理模型的计算设备，例如 CPU 或 GPU。",
    shm_key: "主程序和 Armor 推理进程连接同一块共享内存的标识，只读。",
    model_path: "模型文件的路径。相对路径以项目目录为准。",
    max_batch: "模型支持的推理批量上限，也是流水线推理批量的约束。",
  },
  "armor.inference.resolution": {
    width: "送入模型的图像宽度，单位为像素。",
    height: "送入模型的图像高度，单位为像素。",
  },
  "armor.inference.class_handling": {
    ignore: "直接检测出的类别在此列表中时，后处理会丢弃该结果。",
    mapping: "将通过忽略列表筛选的原类别映射到指定类别，只映射一次。",
  },
  "mcu_telemetry.color": {
    initial: "启动时使用的目标颜色。红方为 0，蓝方为 1，红蓝均检测为 2。",
  },
  "armor.super_power_ekf": {
    observation_lost_timeout_sec: "连续多久没有有效观测后，清除该类别的跟踪状态。",
    min_detect_count: "进入稳定跟踪所需的最少连续有效观测帧数。",
    max_temp_lost_count: "临时失检时允许的最大帧数，用于判断何时结束当前跟踪。",
    initial_radius_m: "初始化跟踪模型时，车体旋转中心到装甲板的距离。",
    max_dt_s: "帧间隔超过此值时，标记时间不连续并清空角速度拟合历史。",
    armor_num: "普通机器人跟踪模型中，围绕车体分布的装甲板数量。",
    joint_update_enabled: "允许同一帧的两块装甲板观测参与一次滤波更新。",
  },
  "armor.super_power_ekf.angular_velocity_fit": {
    window_s: "从最近多久的观测中取样，用于拟合车体角速度。",
    min_samples: "进行车体角速度拟合所需的最少样本数。",
  },
  "armor.super_power_ekf.joint_update": {
    max_joint_nis: "双板联合观测的一致性门限，以归一化创新平方衡量。",
    max_secondary_position_error_m: "副板观测与预测位置之间允许的最大差值。",
    max_secondary_angle_error_rad: "副板观测与预测角度之间允许的最大差值。",
    measurement_variance_scale: "双板联合更新时，观测方差使用的整体倍率。",
    angle_variance_scale: "双板联合更新时，角度观测方差使用的额外倍率。",
  },
  armor: {
    observation_lost_timeout: "前哨站和基地共用的失检时长。超时后重置跟踪或清除保留的位姿。",
    fire_observation_timeout: "输出保护使用的观测时效阈值，依据距最近一次真实观测的时间。",
  },
  "armor.outpost_esekf": {
    init_position_noise: "初始化时位置估计的不确定性系数。",
    init_orientation_noise: "初始化时姿态估计的不确定性系数。",
    init_yaw_rate_noise: "初始化时偏航角速度估计的不确定性系数。",
    init_dz2_noise: "初始化时，第二块装甲板相对参考板高度偏差的不确定性系数。",
    init_dz3_noise: "初始化时，第三块装甲板相对参考板高度偏差的不确定性系数。",
    dz_noise: "滤波预测时装甲板高度偏差的过程噪声系数。",
    dz_search_range: "初始化估计装甲板高度偏差时的搜索半宽。",
    dz_limit: "装甲板高度偏差估计值的绝对上限。",
    position_noise: "滤波预测时位置的过程噪声系数。",
    rotation_noise: "滤波预测时旋转状态的过程噪声系数。",
    measurement_noise: "滤波更新时，图像角点重投影观测的噪声系数。",
    orientation_z_reg_noise: "姿态竖直方向约束对应的观测噪声系数。",
  },
  "armor.target_selection": {
    stage5_stick_priority_m: "上一帧选中且仍有效的目标在距离比较中享有的优先量。",
    slow_angular_velocity_lower: "预测模块进入低转速状态的角速度门限，单位为弧度每秒。",
    slow_angular_velocity_upper: "预测模块退出低转速状态的角速度门限，单位为弧度每秒。",
    fast_angular_velocity_lower: "预测模块退出高转速状态的角速度门限，单位为弧度每秒。",
    fast_angular_velocity_upper: "预测模块进入高转速状态的角速度门限，单位为弧度每秒。",
  },
  "armor.pipeline": {
    queue_max_sizes: "依次设置输入、四个阶段间队列及输出的容量，单位为帧。",
    preprocess_batch: "预处理阶段每批最多取出的帧数。",
    inference_batch: "推理阶段每批最多取出的帧数，受模型批量上限约束。",
    postprocess_batch: "后处理阶段每批最多取出的帧数。",
  },
};
const phaseLabels = {idle: "待启动", starting: "正在重启", ready: "已生效", failed: "启动失败"};
const draft = new Map();
const modelExpansion = new Map();
let config;
let activeConfig;
let selectedGroup = "all";
let selectedTarget = "all";
let busy = false;
let runtimeError = "";

const short = (revision) => revision ? revision.slice(0, 10) : "—";
const sectionOf = (field) => parameterSections.find(({pattern}) => pattern.test(field.key));
const display = (value) => typeof value === "string" ? value : JSON.stringify(value);
const units = {seconds: "s", sec: "s", s: "s", ms: "ms", hz: "Hz", px: "px", mm: "mm", m: "m", rad: "rad", deg: "°"};

function parameterDescription(key) {
  const reference = key.replace(/^armor\.inference\.models\.\d+\./, "armor.inference.");
  const dot = reference.lastIndexOf(".");
  return parameterDescriptions[reference.slice(0, dot)]?.[reference.slice(dot + 1)] ?? "";
}

function sectionPrefix(fields) {
  const parts = fields[0].key.split(".").slice(0, -1);
  for (const field of fields) {
    while (parts.length && !field.key.startsWith(`${parts.join(".")}.`)) parts.pop();
  }
  return parts.join(".");
}

async function request(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Tuner-Token": config.token},
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function notice(message, error = false) {
  const banner = $("notice");
  banner.textContent = message;
  banner.hidden = !message;
  banner.classList.toggle("error", error);
}

function setStatus(status) {
  config.status = status;
  const phase = $("phase");
  phase.dataset.phase = status.phase;
  phase.replaceChildren(document.createElement("span"), document.createTextNode(phaseLabels[status.phase]));
  $("active").textContent = short(status.active);
  $("active").title = status.active || "";
  $("revision").textContent = short(config.revision);
  $("revision").title = config.revision;
  if (status.phase === "ready" && status.active === config.revision && activeConfig !== config.fields) {
    activeConfig = config.fields;
    renderFields();
  }
  if (status.phase === "failed") {
    runtimeError = status.error;
    notice([status.error, status.log].filter(Boolean).join("\n"), true);
  } else if (runtimeError) {
    runtimeError = "";
    notice("");
  }
  if (status.phase === "ready" && $("notice").dataset.operation === "starting") {
    delete $("notice").dataset.operation;
    notice("");
  }
  updateActions();
}

function renderGroups() {
  const used = new Set(config.fields.map((field) => sectionOf(field).group));
  const groups = Object.keys(groupLabels).filter((group) => group === "all" || used.has(group));
  $("groups").replaceChildren(...groups.map((group) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "group";
    button.textContent = groupLabels[group];
    button.setAttribute("aria-current", String(selectedGroup === group));
    button.addEventListener("click", () => {
      selectedGroup = group;
      $("search").value = "";
      renderGroups();
      renderFields();
    });
    return button;
  }));
}

function createEditor(field, row) {
  const input = document.createElement(field.type === "bool" ? "select" : "input");
  input.className = "parameter";
  input.disabled = !field.editable;
  input.setAttribute("aria-label", field.key);
  if (field.type === "bool") {
    input.add(new Option("启用", "true"));
    input.add(new Option("关闭", "false"));
  } else {
    input.type = "text";
    if (field.type === "int" || field.type === "float") input.inputMode = "decimal";
    input.spellcheck = false;
  }
  input.value = draft.has(field.key) ? draft.get(field.key) : display(field.value);
  input.addEventListener("input", () => {
    if (input.value === display(field.value)) draft.delete(field.key);
    else draft.set(field.key, input.value);
    row.dataset.changed = String(draft.has(field.key));
    updateActions();
  });
  return input;
}

function renderFields() {
  const search = $("search").value.trim().toLowerCase();
  const editedOnly = $("modified").checked;
  const showTargets = selectedGroup === "tracking" && !search;
  $("tracking-targets").hidden = !showTargets;
  for (const button of $("tracking-targets").querySelectorAll("[data-target]")) {
    button.setAttribute("aria-pressed", String(button.dataset.target === selectedTarget));
  }
  const selectedModel = config.fields.find((field) => field.key === "armor.inference.model")?.value;
  const current = new Map((activeConfig || []).map((field) => [field.key, field.value]));
  const fieldsBySection = new Map();
  for (const field of config.fields) {
    const section = sectionOf(field);
    if (!fieldsBySection.has(section)) fieldsBySection.set(section, []);
    fieldsBySection.get(section).push(field);
  }
  const rows = [];
  let count = 0;
  for (const section of parameterSections) {
    const sectionFields = fieldsBySection.get(section);
    if (!sectionFields) continue;
    if (!search && selectedGroup !== "all" && section.group !== selectedGroup) continue;
    if (showTargets && selectedTarget !== "all" && !section.targets?.includes(selectedTarget)) continue;
    const fields = sectionFields.filter((field) => {
      if (editedOnly && !draft.has(field.key)) return false;
      const searchText = `${field.key} ${groupLabels[section.group]} ${section.label} ${parameterDescription(field.key)}`;
      return !search || searchText.toLowerCase().includes(search);
    });
    if (!fields.length) continue;
    const prefix = sectionPrefix(sectionFields);
    const heading = document.createElement("tr");
    heading.className = "parameter-section";
    const cell = heading.insertCell();
    cell.colSpan = 3;
    const title = document.createElement("div");
    title.className = "section-title";
    cell.append(title);
    const activeModel = section.model && section.model === selectedModel;
    const label = activeModel ? `${section.label}（当前所选）` : section.label;
    const canCollapse = section.model && !search && !editedOnly;
    const expanded = !canCollapse || (modelExpansion.get(section.model) ?? activeModel);
    if (canCollapse) {
      const button = document.createElement("button");
      button.type = "button";
      button.id = `model-section-${section.model}`;
      button.className = "section-toggle";
      button.textContent = label;
      button.setAttribute("aria-expanded", String(expanded));
      button.addEventListener("click", () => {
        modelExpansion.set(section.model, !expanded);
        renderFields();
        $(button.id).focus();
      });
      title.append(button);
    } else {
      title.textContent = label;
    }
    if (prefix) {
      const path = document.createElement("code");
      path.className = "section-prefix";
      path.textContent = prefix;
      title.append(path);
    }
    rows.push(heading);
    if (expanded) rows.push(...fields.map((field) => renderField(field, current, prefix)));
    count += fields.length;
  }
  $("group-title").textContent = search ? "搜索结果" : groupLabels[selectedGroup];
  $("result-count").textContent = `${count} 个参数`;
  $("empty").hidden = count > 0;
  $("fields").replaceChildren(...rows);
}

function renderField(field, current, prefix) {
  const row = document.createElement("tr");
  row.dataset.changed = String(draft.has(field.key));
  const key = row.insertCell();
  const name = document.createElement("span");
  name.textContent = prefix ? field.key.split(".").at(-1) : field.key;
  name.title = field.key;
  key.append(name);
  const unit = units[field.key.split("_").at(-1)];
  if (unit) {
    const unitLabel = document.createElement("span");
    unitLabel.className = "parameter-unit";
    unitLabel.textContent = unit;
    key.append(unitLabel);
  }
  row.insertCell().textContent = current.has(field.key) ? display(current.get(field.key)) : "—";
  const input = createEditor(field, row);
  row.insertCell().append(input);
  const description = parameterDescription(field.key);
  if (description) {
    const note = document.createElement("p");
    note.className = "parameter-description";
    note.id = `note-${field.key}`;
    note.textContent = description;
    key.append(note);
    input.setAttribute("aria-describedby", note.id);
  }
  return row;
}

function updateActions() {
  const starting = busy || config.status.phase === "starting";
  $("count").textContent = `${draft.size} 项`;
  $("reset").disabled = starting || !draft.size;
  $("apply").disabled = starting;
  $("apply").textContent = starting ? "正在应用…" : "保存并重启";
}

function collectChanges() {
  const changes = {};
  for (const field of config.fields) {
    if (!draft.has(field.key)) continue;
    const text = draft.get(field.key);
    if (field.type === "str") {
      changes[field.key] = text;
      continue;
    }
    try {
      const value = field.type === "float" || field.type === "int" ?
        (text.trim() ? Number(text) : NaN) : JSON.parse(text);
      if (field.type === "int" && !Number.isSafeInteger(value)) throw new Error();
      if (field.type === "float" && !Number.isFinite(value)) throw new Error();
      if (field.type === "list" && !Array.isArray(value)) throw new Error();
      if (field.type === "dict" && (value === null || Object.getPrototypeOf(value) !== Object.prototype)) {
        throw new Error();
      }
      changes[field.key] = value;
    } catch {
      throw new Error(`请检查参数格式：${field.key}`);
    }
  }
  return changes;
}

async function loadConfig() {
  const old = config;
  config = await request("/api/config");
  if (old?.revision !== config.revision) modelExpansion.clear();
  $("machine").textContent = config.machine + ".yaml";
  if (old && old.status.active !== config.status.active && config.status.active !== config.revision) activeConfig = null;
  renderGroups();
  renderFields();
  setStatus(config.status);
}

async function perform(path, payload) {
  if (busy) return;
  busy = true;
  updateActions();
  notice("");
  try {
    await request(path, {base_revision: config.revision, ...payload});
    draft.clear();
    await loadConfig();
    if (config.status.phase === "starting") {
      $("notice").dataset.operation = "starting";
      notice("配置已保存，正在重启进程组。");
    }
    $("history").close();
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    updateActions();
  }
}

$("search").addEventListener("input", () => config && renderFields());
$("modified").addEventListener("change", () => config && renderFields());
$("tracking-targets").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-target]");
  if (!button) return;
  selectedTarget = button.dataset.target;
  renderFields();
});
$("reset").addEventListener("click", () => {
  draft.clear();
  renderFields();
  updateActions();
  notice("");
});
$("apply").addEventListener("click", () => {
  try { perform("/api/apply", {changes: collectChanges()}); }
  catch (error) { notice(error.message, true); }
});
function renderHistory() {
  const entries = config.status.history.map((item) => {
    const row = document.createElement("div");
    row.className = "version";
    const details = document.createElement("div");
    details.className = "version-details";
    const label = document.createElement("strong");
    label.className = item.name ? "version-name" : "mono";
    label.textContent = item.name || short(item.revision);
    label.title = item.revision;
    details.append(label);
    if (item.name) {
      const hash = document.createElement("code");
      hash.className = "caption version-hash";
      hash.textContent = short(item.revision);
      details.append(hash);
    }
    const time = document.createElement("time");
    time.className = "caption";
    time.textContent = new Date(item.time * 1000).toLocaleString();
    details.append(time);
    const actions = document.createElement("div");
    actions.className = "version-actions";
    const rename = document.createElement("button");
    rename.type = "button";
    rename.className = "secondary";
    rename.textContent = "重命名";
    rename.addEventListener("click", () => {
      $("rename-version").dataset.revision = item.revision;
      $("rename-revision").textContent = short(item.revision);
      $("version-name").value = item.name || "";
      $("rename-error").hidden = true;
      $("rename-version").hidden = false;
      $("version-name").focus();
    });
    const restore = document.createElement("button");
    restore.type = "button";
    restore.className = "secondary";
    restore.textContent = item.revision === config.status.active ? "当前生效" : "恢复并重启";
    restore.disabled = item.revision === config.status.active || busy || config.status.phase === "starting";
    restore.addEventListener("click", () => perform("/api/restore", {revision: item.revision}));
    actions.append(rename, restore);
    row.append(details, actions);
    return row;
  });
  if (!entries.length) entries.push(document.createTextNode("暂无已生效的配置版本"));
  $("versions").replaceChildren(...entries);
}

$("show-history").addEventListener("click", () => {
  if (!config) return;
  $("rename-version").hidden = true;
  renderHistory();
  $("history").showModal();
});
$("cancel-rename").addEventListener("click", () => {
  $("rename-version").hidden = true;
});
$("rename-version").addEventListener("submit", async (event) => {
  event.preventDefault();
  const save = $("save-name");
  if (save.disabled) return;
  const error = $("rename-error");
  error.hidden = true;
  save.disabled = true;
  try {
    const result = await request("/api/rename-version", {
      revision: $("rename-version").dataset.revision,
      name: $("version-name").value,
    });
    config.status.history = result.history;
    $("rename-version").hidden = true;
    renderHistory();
  } catch (failure) {
    error.textContent = failure.message;
    error.hidden = false;
  } finally {
    save.disabled = false;
  }
});

async function poll() {
  try {
    if (config && !busy) {
      const snapshot = config;
      const status = await request("/api/status");
      if (!busy && config === snapshot) setStatus(status);
    }
  } catch (error) {
    notice(error.message, true);
  } finally {
    window.setTimeout(poll, 1000);
  }
}

loadConfig().then(poll).catch((error) => notice(error.message, true));
