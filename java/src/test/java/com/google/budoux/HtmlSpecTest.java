/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.google.budoux;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import com.google.gson.annotations.SerializedName;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.HashSet;
import java.util.Set;
import java.util.TreeSet;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.junit.runners.JUnit4;

/** Unit tests for {@link HtmlSpec}. */
@RunWith(JUnit4.class)
public class HtmlSpecTest {

  /**
   * Gson's R8 rules don't keep plain fields. Without {@code @SerializedName}, a field is null in a
   * minified Android app and {@link Parser} fails to load.
   */
  @Test
  public void testDeserializedFieldsHaveSerializedNames() {
    Set<String> names = new HashSet<>();
    Set<String> missing = new TreeSet<>();
    for (Class<?> type : new Class<?>[] {HtmlSpec.class, HtmlSpec.ElementActions.class}) {
      for (Field field : type.getDeclaredFields()) {
        int modifiers = field.getModifiers();
        if (field.isSynthetic()
            || Modifier.isStatic(modifiers)
            || Modifier.isTransient(modifiers)) {
          continue;
        }
        SerializedName annotation = field.getAnnotation(SerializedName.class);
        if (annotation == null) {
          missing.add(type.getSimpleName() + "." + field.getName());
        } else {
          names.add(annotation.value());
        }
      }
    }
    assertEquals(new TreeSet<>(), missing);
    assertTrue(names.contains("block"));
  }
}
