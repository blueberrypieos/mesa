# SPDX-License-Identifier: MIT
# Copyright 2026 The Blueberry Pie OS Authors
pie_gpu_library = static_library('mesa_pie_gpu',
  files('pie_gpu.c', 'pie_sync.c', 'pie_drm.c', 'pie_sync_observe.c'),
  include_directories : include_directories('.', '../../../include'),
  dependencies : [dep_libdrm, dependency('threads')],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false)
dep_libdrm = declare_dependency(link_with : pie_gpu_library,
  dependencies : dep_libdrm, version : '2.4.134')
