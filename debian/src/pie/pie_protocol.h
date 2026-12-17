/* SPDX-License-Identifier: MIT */
/* Copyright 2026 The Blueberry Pie OS Authors */
#ifndef MESA_PIE_PROTOCOL_H
#define MESA_PIE_PROTOCOL_H
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

static inline int pie_protocol_error(const char *where,const char *field,uint64_t got,
                                     const char *comparison,uint64_t expected)
{
   fprintf(stderr,"Mesa PIE: %s: %s got=%" PRIu64 " expected%s%" PRIu64 "\n",
           where,field,got,comparison,expected);
   return EPROTO;
}

/* Pass arguments free of side effects. */
#define PIE_PROTOCOL_CHECK(value,op,expected) \
   (((value) op (expected))?0:pie_protocol_error(__func__,#value,(uint64_t)(value),#op,(uint64_t)(expected)))
#endif
