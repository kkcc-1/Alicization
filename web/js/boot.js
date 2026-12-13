// Diagnostics for hosts that block parts of the page (module scripts, worklets, the microphone).
// Classic script with no dependencies so it runs even when the ES modules cannot load.
(function () {
  function show(msg) {
    var chip = document.getElementById('connChip'), text = document.getElementById('connText');
    if (chip) chip.dataset.state = 'error';
    if (text) text.textContent = msg;
  }
  window.addEventListener('error', function (e) {
    if (!window.__alicizationReady) show('脚本出错：' + (e.message || e.type));
  });
  window.addEventListener('unhandledrejection', function (e) {
    var r = e.reason;
    show('出错：' + (r && r.name ? r.name + ' ' + (r.message || '') : String(r)));
  });
  setTimeout(function () {
    if (!window.__alicizationReady) show('页面脚本加载失败（在这个环境里被拦截了）');
  }, 5000);
})();
