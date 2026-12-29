#pragma once
#include <cstddef>
#include <type_traits>

struct DefaultsV1 {
    int full8, full16, softDiag, confDiag, allowLast;
};
static_assert(std::is_standard_layout_v<DefaultsV1> && std::is_trivially_copyable_v<DefaultsV1>);
static_assert(sizeof(DefaultsV1)==20 && alignof(DefaultsV1)==4);
static_assert(offsetof(DefaultsV1,full8)==0 && offsetof(DefaultsV1,full16)==4);
static_assert(offsetof(DefaultsV1,softDiag)==8 && offsetof(DefaultsV1,confDiag)==12);
static_assert(offsetof(DefaultsV1,allowLast)==16);
#if defined(SEPARATE_VALUES)
extern "C" const DefaultsV1 test_defaults_v1;
#else
inline constexpr DefaultsV1 test_defaults_v1 =
#include "values.inc"
;
#endif
