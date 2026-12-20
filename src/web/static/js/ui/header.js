/**
 * Component Thanh Điều Hướng Trên Cùng (Compact Enterprise Model Dropdowns)
 * - Tự co khít chiều ngang đúng theo tên mô hình đang chọn
 * - Menu thả xuống trắng sạch chuẩn Enterprise với huy hiệu Active / Ready / Pending
 * - Tự động khóa khi đang chạy phân tích video và hỗ trợ đóng bằng Esc / click ngoài
 */

const controls = {
  yolo: {
    root: document.getElementById("dropdown-yolo"),
    trigger: document.getElementById("trigger-yolo"),
    dot: document.getElementById("dot-yolo"),
    label: document.getElementById("label-yolo"),
    menu: document.getElementById("menu-yolo"),
    baseTitle: "Object Detection Model",
  },
  segformer: {
    root: document.getElementById("dropdown-segformer"),
    trigger: document.getElementById("trigger-segformer"),
    dot: document.getElementById("dot-segformer"),
    label: document.getElementById("label-segformer"),
    menu: document.getElementById("menu-segformer"),
    baseTitle: "Semantic Segmentation Model",
  },
};

const DEFAULT_YOLO_OPTIONS = [
  { id: "yolo12l", label: "YOLOv12-L", available: false, expected_file: "weights/yolo_best.pt" },
  { id: "yolo26l", label: "YOLO26-L", available: false, expected_file: "weights/yolo26l_best.pt" },
];

const DEFAULT_SEG_OPTIONS = [
  { id: "segformer_b1", label: "SegFormer MiT-B1", available: false, expected_file: "weights/segformer_b1_best.pth" },
  { id: "segformer_b2", label: "SegFormer MiT-B2", available: false, expected_file: "weights/segformer_best.pth" },
  { id: "segformer_b3", label: "SegFormer MiT-B3", available: false, expected_file: "weights/segformer_b3_best.pth" },
];

let modelChangeHandler = null;

function closeAllMenus(exceptTask = null) {
  Object.entries(controls).forEach(([task, c]) => {
    if (task === exceptTask || !c.root || !c.trigger) return;
    c.root.classList.remove("is-open");
    c.trigger.setAttribute("aria-expanded", "false");
  });
}

function toggleMenu(task) {
  const c = controls[task];
  if (!c?.root || !c?.trigger || c.trigger.disabled) return;
  const willOpen = !c.root.classList.contains("is-open");
  closeAllMenus(willOpen ? task : null);
  c.root.classList.toggle("is-open", willOpen);
  c.trigger.setAttribute("aria-expanded", String(willOpen));
}

function populateMenu(task, options, activeId, fallbackLabel) {
  const c = controls[task];
  if (!c?.menu || !c?.label) return;

  const activeOpt = options.find((o) => o.id === activeId) || options.find((o) => o.available) || options[0];
  c.label.textContent = activeOpt ? activeOpt.label : fallbackLabel;

  c.menu.innerHTML = "";
  options.forEach((opt) => {
    const isActive = opt.id === activeId;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `model-option-btn${isActive ? " is-active" : ""}`;
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", String(isActive));
    btn.disabled = !opt.available;
    if (!opt.available && opt.expected_file) {
      btn.title = `Place ${opt.expected_file} to enable`;
    }

    const nameSpan = document.createElement("span");
    nameSpan.textContent = opt.label;

    const badge = document.createElement("span");
    if (isActive) {
      badge.className = "model-option-badge badge-active";
      badge.textContent = "Active";
    } else if (opt.available) {
      badge.className = "model-option-badge badge-ready";
      badge.textContent = "Ready";
    } else {
      badge.className = "model-option-badge badge-pending";
      badge.textContent = "Pending";
    }

    btn.appendChild(nameSpan);
    btn.appendChild(badge);

    if (opt.available) {
      btn.addEventListener("click", () => {
        closeAllMenus();
        if (!isActive && modelChangeHandler) {
          modelChangeHandler(task, opt.id);
        }
      });
    }

    c.menu.appendChild(btn);
  });
}

export function initHeaderModelSelectors({ onModelChange }) {
  modelChangeHandler = onModelChange;

  Object.entries(controls).forEach(([task, c]) => {
    if (!c.trigger) return;
    c.trigger.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleMenu(task);
    });
  });

  document.addEventListener("click", (e) => {
    const inside = Object.values(controls).some((c) => c.root && c.root.contains(e.target));
    if (!inside) closeAllMenus();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeAllMenus();
  });
}

export function setModelSwitchingState(task, isSwitching) {
  const c = controls[task];
  if (!c?.root || !c?.dot || !c?.trigger) return;

  if (isSwitching) {
    closeAllMenus();
    c.root.classList.add("is-switching");
    c.dot.className = "dot-amber";
    c.trigger.disabled = true;
  } else {
    c.root.classList.remove("is-switching");
    c.trigger.disabled = c.root.classList.contains("is-locked");
  }
}

export function setModelSelectorsLocked(isLocked) {
  if (isLocked) closeAllMenus();
  Object.values(controls).forEach((c) => {
    if (!c.root || !c.trigger) return;
    c.root.classList.toggle("is-locked", Boolean(isLocked));
    c.trigger.title = isLocked ? "Stop analysis before switching AI models" : c.baseTitle;
    c.trigger.disabled = Boolean(isLocked) || c.root.classList.contains("is-switching");
  });
}

export function renderHeaderStatus(models) {
  const yoloLoaded = Boolean(models?.yolo?.loaded);
  const segLoaded = Boolean(models?.segformer?.loaded);

  const yoloOpts = Array.isArray(models?.yolo?.options) && models.yolo.options.length > 0
    ? models.yolo.options
    : DEFAULT_YOLO_OPTIONS;
  const segOpts = Array.isArray(models?.segformer?.options) && models.segformer.options.length > 0
    ? models.segformer.options
    : DEFAULT_SEG_OPTIONS;

  if (controls.yolo.dot) {
    controls.yolo.dot.className = yoloLoaded ? "dot-green" : "dot-amber";
  }
  if (controls.segformer.dot) {
    controls.segformer.dot.className = segLoaded ? "dot-green" : "dot-amber";
  }

  populateMenu("yolo", yoloOpts, models?.yolo?.active_id, "YOLOv12-L");
  populateMenu("segformer", segOpts, models?.segformer?.active_id, "SegFormer MiT-B2");
}
