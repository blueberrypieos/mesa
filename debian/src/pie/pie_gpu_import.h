/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_GPU_IMPORT_H
#define MESA_PIE_GPU_IMPORT_H
#include <stdbool.h>
#include <stdint.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include "pie_protocol.h"

static inline int pie_gpu_import_size(uint64_t size,bool executable)
{
   if(!size||(size&16383))return EINVAL;
   return executable&&size>(16ULL<<20)?E2BIG:0;
}

static inline int pie_gpu_import_address(uint64_t size,uint64_t address,bool executable)
{
   int error=pie_gpu_import_size(size,executable);if(error)return error;
   if(PIE_PROTOCOL_CHECK(address,!=,0)||PIE_PROTOCOL_CHECK(address&4095,==,0)||
      PIE_PROTOCOL_CHECK(address,<=,UINT64_MAX-size))return EINVAL;
   if(!executable)return 0;
   uint64_t alignment=16384;
   while(alignment<size)alignment<<=1;
   if(PIE_PROTOCOL_CHECK(address&(alignment-1),==,0))return EINVAL;
   if(PIE_PROTOCOL_CHECK(address,<=,UINT32_MAX)||PIE_PROTOCOL_CHECK(size,<=,(1ULL<<32)-address)||
      PIE_PROTOCOL_CHECK(size,<=,(16ULL<<20)-(address&((16ULL<<20)-1))))return ERANGE;
   return 0;
}

static inline int pie_gpu_memory_refused(const char *what,uint64_t bytes,int error,int session_error)
{
   if(!error||session_error||error==EPROTO)return error;
   fprintf(stderr,"Mesa PIE: GPU %s of %" PRIu64 " bytes refused: %s\n",what,bytes,strerror(error));
   return ENOMEM;
}
#endif
