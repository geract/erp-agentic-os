require "json"
require "prism"

# Rails declares associations, validations and scopes as receiver-less calls at class level;
# the graph reads them from the AST because the repo has no dynamic dispatch to hide them.
DSL = %w[has_many belongs_to has_one has_and_belongs_to_many validates validate scope enum delegate
         before_action queue_as limits_concurrency include extend
         before_validation after_validation before_save after_save before_create after_create
         before_update after_update before_destroy after_destroy after_commit after_rollback
         after_initialize after_find around_save around_create around_update].freeze

target = ARGV[0] or abort("usage: prism_dump.rb <file-or-dir>")
files = File.directory?(target) ? Dir.glob("#{target}/**/*.rb").sort : [ target ]

def const_name(node)
  return nil if node.nil?
  node.respond_to?(:full_name) ? node.full_name : node.name.to_s
end

def literal(node)
  case node
  when Prism::SymbolNode then node.unescaped
  when Prism::StringNode then node.unescaped
  when Prism::ArrayNode then node.elements.map { |e| literal(e) }
  when Prism::TrueNode then true
  when Prism::FalseNode then false
  when Prism::IntegerNode then node.value
  else node&.slice
  end
end

def emit(record)
  puts JSON.generate(record)
end

def walk(node, file, namespace, owner, method, singleton = false)
  case node
  when Prism::ModuleNode, Prism::ClassNode
    name = [ namespace, const_name(node.constant_path) ].compact.join("::")
    record = { kind: node.is_a?(Prism::ClassNode) ? "class" : "module", name: name, file: file,
               line: node.location.start_line }
    record[:superclass] = const_name(node.superclass) if node.is_a?(Prism::ClassNode) && node.superclass
    emit(record)
    node.compact_child_nodes.each { |child| walk(child, file, name, name, nil) }
    return
  when Prism::SingletonClassNode
    # `class << self` defs are class methods: the erp wraps every IndexService.call in one, and
    # without this they collapsed onto the instance method of the same name (StockManagerService#adjust).
    node.compact_child_nodes.each { |child| walk(child, file, namespace, owner, method, node.expression.is_a?(Prism::SelfNode)) }
    return
  when Prism::DefNode
    separator = node.receiver.is_a?(Prism::SelfNode) || singleton ? "." : "#"
    qualified = "#{owner}#{separator}#{node.name}"
    emit(kind: "method", name: qualified, owner: owner, file: file, line: node.location.start_line,
         end_line: node.location.end_line)
    node.compact_child_nodes.each { |child| walk(child, file, namespace, owner, qualified) }
    return
  when Prism::CallNode
    if method.nil? && owner && node.receiver.nil? && DSL.include?(node.name.to_s)
      args = node.arguments ? node.arguments.arguments : []
      positional = args.reject { |a| a.is_a?(Prism::KeywordHashNode) }.map { |a| literal(a) }
      options = {}
      args.grep(Prism::KeywordHashNode).each do |hash|
        hash.elements.each { |pair| options[literal(pair.key)] = literal(pair.value) if pair.respond_to?(:key) }
      end
      emit(kind: "dsl", owner: owner, call: node.name.to_s, args: positional, options: options, file: file,
           line: node.location.start_line)
    elsif method
      receiver = node.receiver
      receiver_name = receiver.is_a?(Prism::ConstantReadNode) || receiver.is_a?(Prism::ConstantPathNode) ? const_name(receiver) : nil
      emit(kind: "call", from: method, name: node.name.to_s, receiver: receiver_name,
           bare: receiver.nil? || receiver.is_a?(Prism::SelfNode), file: file, line: node.location.start_line)
    end
  end
  node.compact_child_nodes.each { |child| walk(child, file, namespace, owner, method, singleton) }
end

files.each do |file|
  result = Prism.parse_file(file)
  next unless result.success?
  emit(kind: "file", file: file)
  walk(result.value, file, nil, nil, nil)
end
