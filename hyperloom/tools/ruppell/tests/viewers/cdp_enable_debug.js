// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
(function () {
  function all(root) {
    let out = [];
    for (const e of root.querySelectorAll('*')) {
      out.push(e);
      if (e.shadowRoot) out = out.concat(all(e.shadowRoot));
    }
    return out;
  }
  const btns = all(document).filter(e => e.tagName === 'CR-BUTTON' || e.tagName === 'BUTTON');
  const texts = btns.map(b => b.textContent.trim());
  const target = btns.find(b => /enable/i.test(b.textContent));
  if (target) target.click();
  return JSON.stringify({ buttons: texts, clicked: !!target });
})()
