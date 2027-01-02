"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  { href: "/", label: "Watch the cars" },
  { href: "/one-car", label: "The finished car" },
  { href: "/complete", label: "Complete drive" },
  { href: "/history", label: "Project history" },
  { href: "/history/compare", label: "Compare" },
];

export function SiteNav() {
  const path = usePathname();
  const current = PAGES.findLast(({ href }) => path === href || (href !== "/" && path.startsWith(`${href}/`)));
  return (
    <nav aria-label="Pages" className="bg-on-band text-white">
      <div className="mx-auto flex max-w-[1232px] gap-x-5 overflow-x-auto px-4 sm:gap-x-7">
        {PAGES.map(({ href, label }) => (
          <Link
            key={href}
            href={href}
            aria-current={href === current?.href ? "page" : undefined}
            className="flex min-h-11 items-center border-b-3 border-transparent font-medium whitespace-nowrap hover:border-white/50 aria-[current=page]:border-band"
          >
            {label}
          </Link>
        ))}
      </div>
    </nav>
  );
}
