package ffm.llama.jinja;

import java.time.ZonedDateTime;
import java.time.format.TextStyle;
import java.time.temporal.IsoFields;
import java.util.Locale;

/** C's strftime, in the C locale */
final class Strftime {
    
    private Strftime() {}
    
    static String format(String pattern, ZonedDateTime t) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < pattern.length(); i++) {
            char c = pattern.charAt(i);
            if (c != '%' || i + 1 >= pattern.length()) {
                out.append(c);
                continue;
            }
            char f = pattern.charAt(++i);
            // Flags such as %-d are a glibc extension that drops the padding
            boolean noPad = false;
            if (f == '-' && i + 1 < pattern.length()) {
                noPad = true;
                f = pattern.charAt(++i);
            }
            String part = switch (f) {
                case 'a' -> t.getDayOfWeek().getDisplayName(TextStyle.SHORT, Locale.US);
                case 'A' -> t.getDayOfWeek().getDisplayName(TextStyle.FULL, Locale.US);
                case 'b', 'h' -> t.getMonth().getDisplayName(TextStyle.SHORT, Locale.US);
                case 'B' -> t.getMonth().getDisplayName(TextStyle.FULL, Locale.US);
                case 'c' -> format("%a %b %e %H:%M:%S %Y", t);
                case 'C' -> pad(t.getYear() / 100, 2, noPad);
                case 'd' -> pad(t.getDayOfMonth(), 2, noPad);
                case 'D' -> format("%m/%d/%y", t);
                case 'e' -> noPad ? String.valueOf(t.getDayOfMonth()) : String.format(Locale.ROOT, "%2d", t.getDayOfMonth());
                case 'F' -> format("%Y-%m-%d", t);
                case 'g' -> pad(t.get(IsoFields.WEEK_BASED_YEAR) % 100, 2, noPad);
                case 'G' -> String.valueOf(t.get(IsoFields.WEEK_BASED_YEAR));
                case 'H' -> pad(t.getHour(), 2, noPad);
                case 'I' -> pad((t.getHour() + 11) % 12 + 1, 2, noPad);
                case 'j' -> pad(t.getDayOfYear(), 3, noPad);
                case 'm' -> pad(t.getMonthValue(), 2, noPad);
                case 'M' -> pad(t.getMinute(), 2, noPad);
                case 'n' -> "\n";
                case 'p' -> t.getHour() < 12 ? "AM" : "PM";
                case 'r' -> format("%I:%M:%S %p", t);
                case 'R' -> format("%H:%M", t);
                case 's' -> String.valueOf(t.toEpochSecond());
                case 'S' -> pad(t.getSecond(), 2, noPad);
                case 't' -> "\t";
                case 'T' -> format("%H:%M:%S", t);
                case 'u' -> String.valueOf(t.getDayOfWeek().getValue());
                case 'U' -> pad((t.getDayOfYear() + 6 - t.getDayOfWeek().getValue() % 7) / 7, 2, noPad);
                case 'V' -> pad(t.get(IsoFields.WEEK_OF_WEEK_BASED_YEAR), 2, noPad);
                case 'w' -> String.valueOf(t.getDayOfWeek().getValue() % 7);
                case 'W' -> pad((t.getDayOfYear() + 6 - (t.getDayOfWeek().getValue() + 6) % 7) / 7, 2, noPad);
                case 'x' -> format("%m/%d/%y", t);
                case 'X' -> format("%H:%M:%S", t);
                case 'y' -> pad(t.getYear() % 100, 2, noPad);
                case 'Y' -> String.valueOf(t.getYear());
                case 'z' -> {
                    int offset = t.getOffset().getTotalSeconds() / 60;
                    yield (offset < 0 ? "-" : "+") + String.format(Locale.ROOT, "%02d%02d", Math.abs(offset) / 60, Math.abs(offset) % 60);
                }
                case 'Z' -> t.getZone().getDisplayName(TextStyle.SHORT, Locale.US);
                case '%' -> "%";
                default -> "%" + (noPad ? "-" : "") + f;
            };
            out.append(part);
        }
        return out.toString();
    }
    
    private static String pad(int value, int width, boolean noPad) {
        return noPad ? String.valueOf(value) : String.format(Locale.ROOT, "%0" + width + "d", value);
    }
    
}
