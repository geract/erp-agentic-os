require "prism"

# erp/api/AGENTS.md: the concerns under app/services/concerns are top-level constants included as
# `::Name` (never `Services::Concerns::Name`), and every IndexService overrides four methods.
# Both are visible in the AST, so compliance is checked mechanically instead of by review.
FORBIDDEN_PREFIXES = %w[Services Concerns].freeze
INDEX_SERVICE_OVERRIDES = %i[build_scope apply_filters cache_key_prefix serializer_class].freeze

target = ARGV[0] or abort("usage: selfcheck.rb <file-or-dir>")
files = File.directory?(target) ? Dir.glob("#{target}/**/*.rb") : [ target ]

# The outermost constant of A::B::C; nil for a leading `::`, which is top-level by construction.
def root_constant(node)
  node = node.parent while node.is_a?(Prism::ConstantPathNode) && !node.parent.nil?
  node.is_a?(Prism::ConstantPathNode) ? nil : node.name.to_s
end

violations = []
files.each do |file|
  result = Prism.parse_file(file)
  next unless result.success?

  queue = [ result.value ]
  while (node = queue.shift)
    if node.is_a?(Prism::CallNode) && node.receiver.nil? && %i[include extend].include?(node.name) && node.arguments
      node.arguments.arguments.grep(Prism::ConstantPathNode).each do |arg|
        prefix = root_constant(arg)
        if prefix && FORBIDDEN_PREFIXES.include?(prefix)
          violations << "concern_prefix #{file}:#{node.location.start_line} #{arg.slice} (write include ::#{arg.slice.split('::').last})"
        end
      end
    end
    if node.is_a?(Prism::ClassNode) && node.constant_path.name == :IndexService && file.include?("app/services/")
      defined = node.body ? node.body.compact_child_nodes.grep(Prism::DefNode).map(&:name) : []
      missing = INDEX_SERVICE_OVERRIDES - defined
      violations << "index_service_overrides #{file}:#{node.location.start_line} missing #{missing.join(', ')}" unless missing.empty?
    end
    queue.concat(node.compact_child_nodes)
  end
end

if violations.empty?
  puts "OK"
else
  puts violations
  exit 1
end
